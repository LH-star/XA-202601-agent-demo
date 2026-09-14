"""Immutable candidate-profile checks for competition prediction evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from common.errors import ConfigError
from pipeline.model_registry import load_model_registry


_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})
_MODEL_KEYS = ("sensor", "scene", "decision", "det_ir", "det_sar")
_FUSED_MODEL_KEYS = ("sensor", "scene", "decision", "det_ir_old", "det_sar_old", "det_ir", "det_sar")
_EXPECTED_CLASS_COUNTS = {"base": 4, "incremental_candidate": 6}
_PROFILE_STATUSES = frozenset(
    {
        "candidate_pending_official_metrics",
        "submission_ready_pending_official_scoring",
        "candidate_ready_for_final_freeze",
    }
)
_SUBMISSION_READY_STATUSES = frozenset(
    {"submission_ready_pending_official_scoring", "candidate_ready_for_final_freeze"}
)
_RUNTIME_KEYS = (
    "sensor",
    "confidence_threshold",
    "nms_threshold",
    "sensor_minimum_confidence",
    "ir_process_mode",
    "sar_process_mode",
)
_PROCESS_MODES = frozenset(
    {"raw", "denoise_light", "denoise_medium", "denoise_strong", "clahe", "sharpen"}
)
_PROVENANCE_FIELDS = frozenset(
    {
        "base_model_id",
        "base_train_mode",
        "incremental_train_mode",
        "runtime_mode",
        "evidence",
    }
)
_PROVENANCE_EVIDENCE = frozenset(
    {"declared", "legacy_inferred_raw", "legacy_image_process_mode"}
)
_SUBMISSION_SET_FIELDS = frozenset({"state", "output_directory"})


class AcceptanceError(ValueError):
    """Raised when a candidate run cannot be traced to one declared profile."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profile_sha256(value: Mapping[str, object]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mapping(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AcceptanceError(f"{field} must be an object")
    return dict(value)


def _non_empty(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AcceptanceError(f"{field} must be a non-empty string")
    return value.strip()


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AcceptanceError(f"{field} must be a positive integer")
    return value


def _detector_spec(value: object, field: str) -> dict[str, str]:
    """Normalize a detector identity while retaining legacy profile support."""
    if isinstance(value, str):
        return {"version": _non_empty(value, field)}
    raw = _mapping(value, field)
    result = {"version": _non_empty(raw.get("version"), f"{field}.version")}
    if "sha256" in raw:
        digest = _non_empty(raw["sha256"], f"{field}.sha256")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
            raise AcceptanceError(f"{field}.sha256 must be a SHA256 hex digest")
        result["sha256"] = digest.lower()
    return result


def _validate_training_provenance(runtime: Mapping[str, object], value: object) -> None:
    provenance = _mapping(value, "training_provenance")
    if set(provenance) != {"IR", "SAR"}:
        raise AcceptanceError("training_provenance must contain IR and SAR")
    for sensor in ("IR", "SAR"):
        entry = _mapping(provenance[sensor], f"training_provenance.{sensor}")
        if set(entry) != _PROVENANCE_FIELDS:
            raise AcceptanceError(f"training_provenance.{sensor} fields do not match schema")
        _non_empty(entry.get("base_model_id"), f"training_provenance.{sensor}.base_model_id")
        for field in ("base_train_mode", "incremental_train_mode", "runtime_mode"):
            mode = _non_empty(entry.get(field), f"training_provenance.{sensor}.{field}")
            if mode not in _PROCESS_MODES:
                raise AcceptanceError(
                    f"training_provenance.{sensor}.{field} must be a supported preprocessing mode"
                )
        evidence = _non_empty(entry.get("evidence"), f"training_provenance.{sensor}.evidence")
        if evidence not in _PROVENANCE_EVIDENCE:
            raise AcceptanceError(f"training_provenance.{sensor}.evidence is not supported")
        runtime_key = "ir_process_mode" if sensor == "IR" else "sar_process_mode"
        if entry["runtime_mode"] != runtime[runtime_key]:
            raise AcceptanceError(f"training_provenance.{sensor}.runtime_mode does not match runtime.{runtime_key}")


def _fusion_model_keys(state: Mapping[str, object]) -> tuple[str, ...]:
    fusion = state.get("fusion")
    if not isinstance(fusion, dict):
        return _MODEL_KEYS
    if fusion.get("mode") != "class_partition_v1":
        raise AcceptanceError("fusion.mode must be class_partition_v1")
    if fusion.get("old_state") != "base":
        raise AcceptanceError("fusion.old_state must be base")
    if fusion.get("old_classes") != [0, 1, 2, 3]:
        raise AcceptanceError("fusion.old_classes must be [0, 1, 2, 3]")
    if fusion.get("new_classes") != [4, 5]:
        raise AcceptanceError("fusion.new_classes must be [4, 5]")
    return _FUSED_MODEL_KEYS


def _model_registry_path(profile: "AcceptanceProfile") -> Path:
    candidates = (
        profile.path.parent / "model_registry.yaml",
        Path(__file__).resolve().parents[1] / "configs" / "model_registry.yaml",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AcceptanceError("model registry source is missing")


def _validate_base_detector_identity(profile: "AcceptanceProfile") -> None:
    try:
        registry = load_model_registry(_model_registry_path(profile))
    except ConfigError as exc:
        raise AcceptanceError(f"model registry source is invalid: {exc}") from exc

    provenance = _mapping(profile.payload.get("training_provenance"), "training_provenance")
    base_state = _mapping(profile.states.get("base"), "states.base")
    detectors = _mapping(base_state.get("detectors"), "states.base.detectors")
    for sensor, detector_key in (("IR", "IR"), ("SAR", "SAR")):
        base_model_id = _non_empty(
            _mapping(provenance[sensor], f"training_provenance.{sensor}").get("base_model_id"),
            f"training_provenance.{sensor}.base_model_id",
        )
        try:
            registered = registry.get(base_model_id)
        except ConfigError as exc:
            raise AcceptanceError(
                f"training_provenance.{sensor}.base_model_id is not registered: {base_model_id}"
            ) from exc
        expected_prefix = f"det_{sensor.lower()}"
        if registered.module != "detection" or not registered.model_id.startswith(expected_prefix):
            raise AcceptanceError(
                f"training_provenance.{sensor}.base_model_id={base_model_id} has the wrong "
                f"sensor role for {sensor}"
            )
        detector = _detector_spec(
            detectors.get(detector_key),
            f"states.base.detectors.{detector_key}",
        )
        expected_version = f"{registered.model_id}@{registered.version}"
        if detector["version"] != expected_version:
            raise AcceptanceError(
                f"training_provenance.{sensor}.base_model_id={base_model_id} does not match "
                f"states.base.detectors.{detector_key}.version={detector['version']} "
                f"(expected {expected_version})"
            )


def validate_acceptance_profile(
    profile: "AcceptanceProfile", *, require_final_freeze: bool = False, require_submission_ready: bool = False
) -> None:
    """Validate model provenance before treating a profile as freezeable."""

    for state_name, expected_count in _EXPECTED_CLASS_COUNTS.items():
        state = _mapping(profile.states.get(state_name), f"states.{state_name}")
        class_count = _positive_int(state.get("class_count"), f"states.{state_name}.class_count")
        if class_count != expected_count:
            raise AcceptanceError(
                f"states.{state_name}.class_count must be {expected_count}"
            )
    _validate_base_detector_identity(profile)
    if require_final_freeze and profile.payload.get("status") != "candidate_ready_for_final_freeze":
        raise AcceptanceError(
            f"{profile.payload.get('status')} profile cannot be final-frozen; "
            "official metrics and provenance evidence are still pending"
        )
    if require_submission_ready and profile.payload.get("status") not in _SUBMISSION_READY_STATUSES:
        raise AcceptanceError(
            f"{profile.payload.get('status')} profile cannot be submitted; "
            "verified runtime and prediction evidence are still pending"
        )


@dataclass(frozen=True, slots=True)
class AcceptanceProfile:
    path: Path
    payload: dict[str, object]
    sha256: str

    @property
    def runtime(self) -> dict[str, object]:
        return dict(self.payload["runtime"])

    @property
    def states(self) -> dict[str, dict[str, object]]:
        return {name: dict(value) for name, value in self.payload["states"].items()}

    @property
    def models(self) -> dict[str, dict[str, object]]:
        return {name: dict(value) for name, value in self.payload.get("models", {}).items()}

    @property
    def submission_sets(self) -> dict[str, dict[str, str]]:
        raw = self.payload.get("submission_sets", {})
        return {name: dict(value) for name, value in raw.items()}

    def with_model_hashes(self, hashes: Mapping[str, str]) -> "AcceptanceProfile":
        payload = dict(self.payload)
        models = self.models
        for name, digest in hashes.items():
            model = dict(models.get(name, {}))
            model["sha256"] = _non_empty(digest, f"models.{name}.sha256")
            models[name] = model
        payload["models"] = models
        return replace(self, payload=payload, sha256=_profile_sha256(payload))


def load_acceptance_profile(path: str | Path) -> AcceptanceProfile:
    source = Path(path).resolve()
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise AcceptanceError(f"unable to read acceptance profile: {source}") from exc
    payload = _mapping(payload, "acceptance profile")
    if payload.get("schema_version") != "xa_competition_acceptance_v1":
        raise AcceptanceError("unsupported acceptance profile schema_version")
    if payload.get("status") not in _PROFILE_STATUSES:
        raise AcceptanceError("unsupported acceptance profile status")
    runtime = _mapping(payload.get("runtime"), "runtime")
    missing_runtime = [key for key in _RUNTIME_KEYS if key not in runtime]
    if missing_runtime:
        raise AcceptanceError(f"runtime is missing fields: {missing_runtime}")
    if runtime["sensor"] != "AUTO":
        raise AcceptanceError("runtime.sensor must be AUTO for anonymous official input")
    if runtime["ir_process_mode"] != "raw":
        raise AcceptanceError("optimized IR route requires ir_process_mode=raw")
    states = _mapping(payload.get("states"), "states")
    if set(states) != {"base", "incremental_candidate"}:
        raise AcceptanceError("states must contain exactly base and incremental_candidate")
    namespaces: set[str] = set()
    for state_name, value in states.items():
        state = _mapping(value, f"states.{state_name}")
        class_count = _positive_int(state.get("class_count"), f"states.{state_name}.class_count")
        expected_class_count = _EXPECTED_CLASS_COUNTS[state_name]
        if class_count != expected_class_count:
            raise AcceptanceError(
                f"states.{state_name}.class_count must be {expected_class_count}"
            )
        namespace = _non_empty(state.get("prediction_namespace"), f"states.{state_name}.prediction_namespace")
        if namespace in namespaces:
            raise AcceptanceError("prediction namespaces must be distinct")
        namespaces.add(namespace)
        detectors = _mapping(state.get("detectors"), f"states.{state_name}.detectors")
        if set(detectors) != {"IR", "SAR"}:
            raise AcceptanceError(f"states.{state_name}.detectors must contain IR and SAR")
        for sensor, detector in detectors.items():
            _detector_spec(detector, f"states.{state_name}.detectors.{sensor}")
        _fusion_model_keys(state)
    _validate_training_provenance(runtime, payload.get("training_provenance"))
    _validate_submission_sets(states, payload.get("submission_sets"))
    profile = AcceptanceProfile(source, payload, _profile_sha256(payload))
    if profile.payload["status"] in _SUBMISSION_READY_STATUSES:
        validate_acceptance_profile(profile)
    return profile


def _validate_submission_sets(states: Mapping[str, object], value: object) -> None:
    if value is None:
        return
    submission_sets = _mapping(value, "submission_sets")
    for name, raw in submission_sets.items():
        _non_empty(name, "submission_sets key")
        entry = _mapping(raw, f"submission_sets.{name}")
        if set(entry) != _SUBMISSION_SET_FIELDS:
            raise AcceptanceError(f"submission_sets.{name} fields do not match schema")
        state = _non_empty(entry.get("state"), f"submission_sets.{name}.state")
        if state not in states:
            raise AcceptanceError(f"submission_sets.{name}.state is unknown")
        output_directory = _non_empty(entry.get("output_directory"), f"submission_sets.{name}.output_directory")
        if output_directory in {".", ".."} or "/" in output_directory or "\\" in output_directory:
            raise AcceptanceError(f"submission_sets.{name}.output_directory must be a directory name")


def submission_set_directory(profile: AcceptanceProfile, state: str, submission_set: str | None) -> tuple[str, str | None]:
    """Resolve the directory name for an optional official three-result role."""

    if submission_set is None:
        return (
            _non_empty(profile.states[state].get("prediction_namespace"), f"states.{state}.prediction_namespace"),
            None,
        )
    entry = profile.submission_sets.get(submission_set)
    if entry is None:
        raise AcceptanceError(f"unknown submission_set: {submission_set}")
    if entry["state"] != state:
        raise AcceptanceError("submission_set state does not match acceptance state")
    return entry["output_directory"], submission_set


def _expected_model_specs(profile: AcceptanceProfile, state: str) -> dict[str, dict[str, object]]:
    try:
        selection = profile.states[state]
    except KeyError as exc:
        raise AcceptanceError(f"unknown acceptance state: {state}") from exc
    expected: dict[str, dict[str, object]] = {}
    for key in ("sensor", "scene", "decision"):
        model = profile.models.get(key, {})
        if model:
            expected[key] = model
    detectors = _mapping(selection["detectors"], f"states.{state}.detectors")
    expected["det_ir"] = _detector_spec(detectors["IR"], f"states.{state}.detectors.IR")
    expected["det_sar"] = _detector_spec(detectors["SAR"], f"states.{state}.detectors.SAR")
    if _fusion_model_keys(selection) == _FUSED_MODEL_KEYS:
        base_detectors = _mapping(profile.states["base"]["detectors"], "states.base.detectors")
        expected["det_ir_old"] = _detector_spec(base_detectors["IR"], "states.base.detectors.IR")
        expected["det_sar_old"] = _detector_spec(base_detectors["SAR"], "states.base.detectors.SAR")
    return expected


def validate_acceptance_runtime(profile: AcceptanceProfile, state: str, runtime: Mapping[str, object]) -> None:
    _validate_base_detector_identity(profile)
    for key, expected in profile.runtime.items():
        if runtime.get(key) != expected:
            raise AcceptanceError(f"runtime.{key} does not match acceptance profile")
    state_config = profile.states.get(state)
    if state_config is None:
        raise AcceptanceError(f"unknown acceptance state: {state}")
    required_model_keys = _fusion_model_keys(state_config)
    models = _mapping(runtime.get("models"), "runtime.models")
    if set(models) != set(required_model_keys):
        raise AcceptanceError(f"runtime.models must contain {', '.join(required_model_keys)}")
    if runtime.get("class_count") != _positive_int(state_config.get("class_count"), f"states.{state}.class_count"):
        raise AcceptanceError("runtime.class_count does not match acceptance profile state")
    expected_specs = _expected_model_specs(profile, state)
    for name in required_model_keys:
        model = _mapping(models[name], f"runtime.models.{name}")
        path = Path(model.get("path", ""))
        if not path.is_file():
            raise AcceptanceError(f"runtime model does not exist: {name}")
        expected = expected_specs.get(name, {})
        expected_version = expected.get("version")
        if expected_version is not None and model.get("version") != expected_version:
            raise AcceptanceError(f"runtime.models.{name}.version does not match acceptance profile")
        expected_hash = expected.get("sha256", profile.models.get(name, {}).get("sha256"))
        if expected_hash is not None and _sha256_file(path) != expected_hash:
            raise AcceptanceError(f"runtime.models.{name}.sha256 does not match acceptance profile")


def _inventory(input_root: Path) -> dict[str, object]:
    paths = tuple(sorted((path for path in input_root.rglob("*") if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES), key=lambda item: item.relative_to(input_root).as_posix()))
    if not paths:
        raise AcceptanceError("input_root contains no supported images")
    files = [{"path": path.relative_to(input_root).as_posix(), "sha256": _sha256_file(path)} for path in paths]
    encoded = json.dumps(files, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return {"image_count": len(files), "files": files, "sha256": hashlib.sha256(encoded).hexdigest()}


def build_acceptance_manifest(
    profile: AcceptanceProfile,
    state: str,
    runtime: Mapping[str, object],
    *,
    input_root: str | Path,
    output_root: str | Path,
    measured_runs: int,
    input_image_count: int,
    submission_set: str | None = None,
) -> dict[str, object]:
    validate_acceptance_runtime(profile, state, runtime)
    source = Path(input_root).resolve()
    destination = Path(output_root).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise AcceptanceError("input_root and output_root must not overlap")
    expected_namespace, resolved_submission_set = submission_set_directory(profile, state, submission_set)
    if destination.name != expected_namespace:
        raise AcceptanceError(
            "output_root name must match the acceptance prediction_namespace"
        )
    inventory = _inventory(source)
    if inventory["image_count"] != input_image_count:
        raise AcceptanceError("reported input_image_count does not match input inventory")
    if measured_runs <= 0:
        raise AcceptanceError("measured_runs must be positive")
    runtime_models = _mapping(runtime["models"], "runtime.models")
    required_model_keys = _fusion_model_keys(profile.states[state])
    models = {
        name: {
            "version": _mapping(runtime_models[name], f"runtime.models.{name}")["version"],
            "sha256": _sha256_file(Path(_mapping(runtime_models[name], f"runtime.models.{name}")["path"])),
        }
        for name in required_model_keys
    }
    return {
        "schema_version": "xa_competition_acceptance_run_v1",
        "profile_sha256": profile.sha256,
        "state": state,
        "submission_set": resolved_submission_set,
        "prediction_namespace": expected_namespace,
        "runtime": {key: runtime[key] for key in (*_RUNTIME_KEYS, "class_count")},
        "models": models,
        "input_inventory": inventory,
        "output_root": str(destination),
        "measured_runs": measured_runs,
        "input_reused": measured_runs != input_image_count,
    }
