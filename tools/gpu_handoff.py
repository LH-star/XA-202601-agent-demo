"""Package and verify private GPU training result handoffs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import shutil
import stat
import struct
import sys
from typing import Any, Mapping, Sequence
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

from common.errors import ConfigError
from pipeline.model_registry import ModelRegistry, load_model_registry


_SCHEMA_VERSION = "xa_gpu_handoff_v1"
_PROFILES = {"incremental_round_1", "decision_v2"}
_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_MAX_MEMBERS = 64
_MAX_MEMBER_BYTES = 4 * 1024**3
_MAX_TOTAL_BYTES = 8 * 1024**3
_DEFAULT_REGISTRY = Path(__file__).resolve().parents[1] / "configs" / "model_registry.yaml"
_INCREMENTAL_BASE_MODELS = {
    "ir": frozenset({"det_ir_v1", "det_ir_opt_v1"}),
    "sar": frozenset({"det_sar_v1", "det_sar_opt_v1"}),
}
_PROCESS_MODES = frozenset(
    {"raw", "denoise_light", "denoise_medium", "denoise_strong", "clahe", "sharpen"}
)
_OFFICIAL_VALIDATION_POLICY = {
    "strategy": "stratified_holdout_v1",
    "fraction": 0.2,
    "seed": 20260705,
}
_INCREMENTAL_SUMMARY_FIELDS = frozenset(
    {
        "sensor_type",
        "base_model_version",
        "base_model_sha256",
        "candidate_model_version",
        "candidate_sha256",
        "data_version",
        "seed",
        "kd_step_count",
        "preprocessing",
    }
)
_LEGACY_INCREMENTAL_SUMMARY_FIELDS = _INCREMENTAL_SUMMARY_FIELDS - {"preprocessing"}


class GPUHandoffError(ValueError):
    """Raised when a GPU result archive cannot be trusted."""


def _sha256_path(path: Path) -> str:
    digest = sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise GPUHandoffError(f"unable to read handoff file: {path}") from exc
    return digest.hexdigest()


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GPUHandoffError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise GPUHandoffError(f"non-finite JSON value is not allowed: {value}")


def _load_strict_json(data: bytes, label: str) -> dict[str, Any]:
    try:
        text = data.decode("utf-8")
        value = json.loads(
            text,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except GPUHandoffError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GPUHandoffError(f"invalid strict JSON: {label}") from exc
    if not isinstance(value, dict):
        raise GPUHandoffError(f"JSON root must be an object: {label}")
    return value


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        return (
            json.dumps(
                value,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise GPUHandoffError("handoff manifest is not strict JSON serializable") from exc


def _required_text(mapping: Mapping[str, Any], field: str) -> str:
    value = mapping.get(field)
    if not isinstance(value, str) or not value.strip():
        raise GPUHandoffError(f"{field} must be a non-empty string")
    return value.strip()


def _required_digest(mapping: Mapping[str, Any], field: str) -> str:
    value = _required_text(mapping, field)
    if not _DIGEST_PATTERN.fullmatch(value):
        raise GPUHandoffError(f"{field} must be a lowercase SHA256 digest")
    return value


def _finite_number(mapping: Mapping[str, Any], field: str) -> float:
    value = mapping.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GPUHandoffError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise GPUHandoffError(f"{field} must be a finite number")
    return result


def _preprocessing_summary(metadata: Mapping[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Normalize candidate preprocessing without inventing missing legacy evidence."""

    declared = metadata.get("preprocessing")
    if declared is None:
        legacy_mode = metadata.get("image_process_mode")
        if legacy_mode is None:
            return (
                {
                    "base_train_mode": "unknown",
                    "incremental_train_mode": "raw",
                    "runtime_mode": "raw",
                    "evidence": "legacy_inferred_raw",
                },
                ["legacy_preprocess_mode_missing"],
            )
        if legacy_mode not in _PROCESS_MODES:
            raise GPUHandoffError("image_process_mode must be a supported preprocessing mode")
        return (
            {
                "base_train_mode": "unknown",
                "incremental_train_mode": legacy_mode,
                "runtime_mode": legacy_mode,
                "evidence": "legacy_image_process_mode",
            },
            [],
        )

    if not isinstance(declared, Mapping):
        raise GPUHandoffError("preprocessing must be an object")
    expected = {
        "base_train_mode",
        "incremental_train_mode",
        "runtime_mode",
        "evidence",
    }
    if set(declared) != expected:
        raise GPUHandoffError("preprocessing fields do not match schema")
    result: dict[str, str] = {}
    for field in expected:
        value = declared.get(field)
        if not isinstance(value, str) or not value.strip():
            raise GPUHandoffError(f"preprocessing.{field} must be a non-empty string")
        result[field] = value.strip()
    for field in ("base_train_mode", "incremental_train_mode", "runtime_mode"):
        if result[field] not in _PROCESS_MODES:
            raise GPUHandoffError(f"preprocessing.{field} must be a supported preprocessing mode")
    if result["evidence"] != "declared":
        raise GPUHandoffError("preprocessing.evidence must be declared")
    return result, []


def _validate_independent_validation_evidence(
    metadata: Mapping[str, Any],
    *,
    sensor: str,
) -> None:
    evidence = metadata.get("validation_split")
    if not isinstance(evidence, Mapping):
        raise GPUHandoffError(f"{sensor} metadata must include independent validation evidence")

    expected_fields = {
        "strategy",
        "fraction",
        "seed",
        "train_images",
        "val_images",
        "train_class_ids",
        "val_class_ids",
        "train_list_sha256",
        "val_list_sha256",
    }
    if set(evidence) != expected_fields:
        raise GPUHandoffError(f"{sensor} validation evidence fields do not match schema")
    for field, expected in _OFFICIAL_VALIDATION_POLICY.items():
        if evidence.get(field) != expected:
            raise GPUHandoffError(
                f"{sensor} validation {field} must be {expected!r}"
            )

    for field in ("train_images", "val_images"):
        value = evidence.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise GPUHandoffError(f"{sensor} validation {field} must be a positive integer")

    class_lists: dict[str, list[int]] = {}
    for field in ("train_class_ids", "val_class_ids"):
        value = evidence.get(field)
        if (
            not isinstance(value, list)
            or not value
            or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        ):
            raise GPUHandoffError(f"{sensor} validation {field} must be a non-empty integer list")
        if value != sorted(set(value)):
            raise GPUHandoffError(f"{sensor} validation {field} must be sorted and unique")
        class_lists[field] = value
    if class_lists["train_class_ids"] != class_lists["val_class_ids"]:
        raise GPUHandoffError(f"{sensor} validation train and val class coverage must match")
    if not {4, 5}.issubset(class_lists["val_class_ids"]):
        raise GPUHandoffError(f"{sensor} validation evidence must cover both new classes")

    train_digest = _required_digest(evidence, "train_list_sha256")
    val_digest = _required_digest(evidence, "val_list_sha256")
    if train_digest == val_digest:
        raise GPUHandoffError(f"{sensor} validation train and val manifests must differ")


def _load_registry(path: str | Path) -> ModelRegistry:
    try:
        return load_model_registry(path)
    except (ConfigError, OSError) as exc:
        raise GPUHandoffError(f"unable to load model registry: {path}") from exc


def _validate_environment(environment: Mapping[str, Any]) -> dict[str, Any]:
    required_text = ("python", "torch", "ultralytics", "cuda_runtime", "gpu_name", "platform")
    result = {field: _required_text(environment, field) for field in required_text}
    cuda_available = environment.get("cuda_available")
    if not isinstance(cuda_available, bool):
        raise GPUHandoffError("environment.cuda_available must be a boolean")
    if not cuda_available:
        raise GPUHandoffError("GPU handoff requires a CUDA-capable training environment")
    result["cuda_available"] = cuda_available
    return result


def collect_environment() -> dict[str, Any]:
    """Collect the runtime identity embedded in a handoff manifest."""

    try:
        import torch

        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        cuda_runtime = str(torch.version.cuda or "none")
        gpu_name = str(torch.cuda.get_device_name(0)) if cuda_available else "none"
    except Exception:
        torch_version = "unavailable"
        cuda_available = False
        cuda_runtime = "none"
        gpu_name = "none"
    try:
        import ultralytics

        ultralytics_version = str(ultralytics.__version__)
    except Exception:
        ultralytics_version = "unavailable"
    return {
        "python": platform.python_version(),
        "torch": torch_version,
        "ultralytics": ultralytics_version,
        "cuda_available": cuda_available,
        "cuda_runtime": cuda_runtime,
        "gpu_name": gpu_name,
        "platform": platform.platform(),
    }


def _validate_incremental_metadata(
    metadata: Mapping[str, Any],
    *,
    sensor: str,
    candidate_digest: str,
    registry: ModelRegistry,
) -> dict[str, Any]:
    allowed_models = _INCREMENTAL_BASE_MODELS[sensor]
    base_model = _required_text(metadata, "base_model_version")
    if base_model not in allowed_models:
        raise GPUHandoffError(
            f"{sensor} metadata must use one of {sorted(allowed_models)}, got {base_model}"
        )
    try:
        resource = registry.get(base_model)
    except ConfigError as exc:
        raise GPUHandoffError(f"unknown registered base model: {base_model}") from exc
    if resource.module != "detection" or resource.backend != "pytorch":
        raise GPUHandoffError(f"registered base model is not a PyTorch detector: {base_model}")
    if resource.sha256 is None:
        raise GPUHandoffError(f"registered base model must declare sha256: {base_model}")
    base_digest = _required_digest(metadata, "base_model_sha256")
    if base_digest != resource.sha256:
        raise GPUHandoffError(f"registered base sha256 mismatch for {base_model}")
    preprocessing, _ = _preprocessing_summary(metadata)
    _validate_independent_validation_evidence(metadata, sensor=sensor)
    if _required_digest(metadata, "checkpoint_sha256") != candidate_digest:
        raise GPUHandoffError(f"candidate sha256 mismatch for {sensor}")
    if metadata.get("official_eligible") is not True or metadata.get("promotable") is not False:
        raise GPUHandoffError(f"{sensor} candidate must be pending official evaluation")
    if _required_text(metadata, "distillation_backend") != "ultralytics_feature_distillation":
        raise GPUHandoffError(f"{sensor} metadata has an unsupported distillation backend")
    kd_steps = metadata.get("kd_step_count")
    if isinstance(kd_steps, bool) or not isinstance(kd_steps, int) or kd_steps <= 0:
        raise GPUHandoffError(f"{sensor} metadata must record positive kd_step_count")
    if metadata.get("old_class_output_distillation") != "old_class_bernoulli_kl_v1":
        raise GPUHandoffError(f"{sensor} metadata must prove old-class output distillation")
    if metadata.get("teacher_foreground_threshold") != 0.25:
        raise GPUHandoffError(f"{sensor} metadata has an unsupported teacher foreground threshold")
    output_steps = metadata.get("old_class_output_steps")
    positive_steps = metadata.get("old_class_output_positive_steps")
    if (isinstance(output_steps, bool) or not isinstance(output_steps, int)
            or isinstance(positive_steps, bool) or not isinstance(positive_steps, int)
            or not 0 < positive_steps <= output_steps <= kd_steps):
        raise GPUHandoffError(f"{sensor} metadata must record valid positive old-class output steps")
    teacher_device = _required_text(metadata, "teacher_device")
    student_device = _required_text(metadata, "student_device")
    if teacher_device != student_device or not teacher_device.startswith("cuda"):
        raise GPUHandoffError(f"{sensor} metadata must prove matching CUDA devices")
    convergence = metadata.get("convergence_log")
    if not isinstance(convergence, list) or not convergence:
        raise GPUHandoffError(f"{sensor} metadata convergence_log must not be empty")
    _finite_number(metadata, "training_time_ms")
    seed = metadata.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise GPUHandoffError(f"{sensor} metadata seed must be an integer")
    snapshot = metadata.get("config_snapshot")
    if not isinstance(snapshot, dict):
        raise GPUHandoffError(f"{sensor} metadata config_snapshot must be an object")
    official = snapshot.get("official_round")
    if not isinstance(official, dict) or official.get("sensor_type") != sensor.upper():
        raise GPUHandoffError(f"{sensor} metadata sensor route is inconsistent")
    return {
        "sensor_type": sensor.upper(),
        "base_model_version": base_model,
        "base_model_sha256": base_digest,
        "candidate_model_version": _required_text(metadata, "candidate_model_version"),
        "candidate_sha256": candidate_digest,
        "data_version": _required_text(metadata, "data_version"),
        "seed": seed,
        "kd_step_count": kd_steps,
        "preprocessing": preprocessing,
    }


def _incremental_payload(
    source_root: Path,
    commands_path: Path,
    registry: ModelRegistry,
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    files: dict[str, Path] = {}
    models: list[dict[str, Any]] = []
    for sensor in ("ir", "sar"):
        directory = source_root / sensor
        candidate = directory / "candidate_round_1.pt"
        metadata_path = directory / "training_metadata.json"
        if not candidate.is_file() or not metadata_path.is_file():
            raise GPUHandoffError(f"missing required {sensor} incremental training output")
        metadata = _load_strict_json(metadata_path.read_bytes(), str(metadata_path))
        digest = _sha256_path(candidate)
        models.append(
            _validate_incremental_metadata(
                metadata,
                sensor=sensor,
                candidate_digest=digest,
                registry=registry,
            )
        )
        files[f"payload/{sensor}/candidate_round_1.pt"] = candidate
        files[f"payload/{sensor}/training_metadata.json"] = metadata_path
    if not commands_path.is_file():
        raise GPUHandoffError(f"commands file not found: {commands_path}")
    files["payload/commands.txt"] = commands_path
    return files, models


def _decision_payload(source_root: Path, commands_path: Path) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    relative_paths = (
        "plan.json",
        "run_report.json",
        "validation_comparison.json",
        "validation_comparison.csv",
        "decision_v2_candidate/model.pth",
    )
    files: dict[str, Path] = {}
    for relative in relative_paths:
        source = source_root / Path(relative)
        if not source.is_file():
            raise GPUHandoffError(f"missing required Decision v2 output: {relative}")
        files[f"payload/decision_v2/{PurePosixPath(relative).as_posix()}"] = source
    if not commands_path.is_file():
        raise GPUHandoffError(f"commands file not found: {commands_path}")
    files["payload/commands.txt"] = commands_path
    candidate = source_root / "decision_v2_candidate" / "model.pth"
    return files, [
        {
            "candidate_model_version": "decision_v2_candidate",
            "candidate_sha256": _sha256_path(candidate),
        }
    ]


def _file_entries(files: Mapping[str, Path]) -> list[dict[str, Any]]:
    result = []
    for archive_path in sorted(files):
        source = files[archive_path]
        try:
            size = source.stat().st_size
        except OSError as exc:
            raise GPUHandoffError(f"unable to stat handoff file: {source}") from exc
        result.append(
            {"path": archive_path, "size": size, "sha256": _sha256_path(source)}
        )
    return result


def _bundle_id(profile: str, entries: Sequence[Mapping[str, Any]]) -> str:
    canonical = json.dumps(list(entries), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"{profile}_{sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def pack_gpu_handoff(
    *,
    profile: str,
    source_root: str | Path,
    commands_path: str | Path,
    output_path: str | Path,
    registry_path: str | Path = _DEFAULT_REGISTRY,
    environment: Mapping[str, Any] | None = None,
    created_at_utc: str | None = None,
) -> Path:
    """Create a private, self-verifying GPU result archive."""

    if profile not in _PROFILES:
        raise GPUHandoffError(f"unsupported handoff profile: {profile}")
    source = Path(source_root).resolve()
    commands = Path(commands_path).resolve()
    if profile == "incremental_round_1":
        registry = _load_registry(registry_path)
        files, models = _incremental_payload(source, commands, registry)
    else:
        files, models = _decision_payload(source, commands)
    entries = _file_entries(files)
    bundle_id = _bundle_id(profile, entries)
    timestamp = created_at_utc or datetime.now(timezone.utc).isoformat()
    try:
        datetime.fromisoformat(timestamp)
    except (TypeError, ValueError) as exc:
        raise GPUHandoffError("created_at_utc must be an ISO-8601 timestamp") from exc
    manifest = {
        "schema_version": _SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "profile": profile,
        "created_at_utc": timestamp,
        "environment": _validate_environment(environment or collect_environment()),
        "models": models,
        "files": entries,
    }
    manifest_bytes = _json_bytes(manifest)

    output = Path(output_path).resolve()
    if output.exists():
        raise GPUHandoffError(f"handoff output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{uuid4().hex}")
    try:
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED, allowZip64=True) as archive:
            for archive_path in sorted(files):
                archive.write(files[archive_path], arcname=archive_path)
            archive.writestr("handoff_manifest.json", manifest_bytes)
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return output


def _validate_zip_member(info: ZipInfo) -> None:
    name = info.filename
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    mode = (info.external_attr >> 16) & 0xFFFF
    unsafe = (
        not name
        or "\\" in name
        or name.endswith("/")
        or posix.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or any(part in {"", ".", ".."} for part in posix.parts)
        or stat.S_ISLNK(mode)
    )
    if unsafe:
        raise GPUHandoffError(f"unsafe zip member: {name}")
    if info.file_size < 0 or info.file_size > _MAX_MEMBER_BYTES:
        raise GPUHandoffError(f"unsafe zip member size: {name}")


def _validate_raw_local_filename(archive: ZipFile, info: ZipInfo) -> None:
    """Reject names hidden by zipfile's Windows path normalization."""

    stream = archive.fp
    if stream is None:
        raise GPUHandoffError("handoff archive is closed")
    stream.seek(info.header_offset)
    header = stream.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        raise GPUHandoffError(f"unsafe zip member header: {info.filename}")
    filename_length, extra_length = struct.unpack_from("<HH", header, 26)
    raw_name = stream.read(filename_length)
    if len(raw_name) != filename_length or b"\\" in raw_name or b"\x00" in raw_name:
        raise GPUHandoffError(f"unsafe zip member: {info.filename}")
    if len(stream.read(extra_length)) != extra_length:
        raise GPUHandoffError(f"unsafe zip member header: {info.filename}")


def _validate_manifest_shape(manifest: Mapping[str, Any]) -> tuple[str, str, list[dict[str, Any]]]:
    expected = {
        "schema_version",
        "bundle_id",
        "profile",
        "created_at_utc",
        "environment",
        "models",
        "files",
    }
    if set(manifest) != expected:
        raise GPUHandoffError("handoff manifest fields do not match schema")
    if manifest.get("schema_version") != _SCHEMA_VERSION:
        raise GPUHandoffError("unsupported handoff schema_version")
    profile = _required_text(manifest, "profile")
    if profile not in _PROFILES:
        raise GPUHandoffError(f"unsupported handoff profile: {profile}")
    bundle_id = _required_text(manifest, "bundle_id")
    environment = manifest.get("environment")
    if not isinstance(environment, dict):
        raise GPUHandoffError("environment must be an object")
    _validate_environment(environment)
    models = manifest.get("models")
    if not isinstance(models, list) or not all(isinstance(model, dict) for model in models):
        raise GPUHandoffError("models must be an array of objects")
    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise GPUHandoffError("files must be a non-empty array")
    entries: list[dict[str, Any]] = []
    paths: set[str] = set()
    for raw in raw_files:
        if not isinstance(raw, dict) or set(raw) != {"path", "size", "sha256"}:
            raise GPUHandoffError("invalid handoff file entry")
        path = _required_text(raw, "path")
        if path in paths:
            raise GPUHandoffError(f"duplicate manifest file path: {path}")
        paths.add(path)
        size = raw.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise GPUHandoffError(f"invalid handoff file size: {path}")
        entries.append({"path": path, "size": size, "sha256": _required_digest(raw, "sha256")})
    if bundle_id != _bundle_id(profile, entries):
        raise GPUHandoffError("bundle_id does not match handoff file manifest")
    return profile, bundle_id, entries


def _verify_incremental_archive(
    archive: ZipFile,
    entries: Mapping[str, Mapping[str, Any]],
    models: Sequence[Mapping[str, Any]],
    registry: ModelRegistry,
) -> list[str]:
    required = {
        "payload/ir/candidate_round_1.pt",
        "payload/ir/training_metadata.json",
        "payload/sar/candidate_round_1.pt",
        "payload/sar/training_metadata.json",
        "payload/commands.txt",
    }
    if set(entries) != required:
        raise GPUHandoffError("incremental handoff required files are incomplete")
    validated_models = []
    warnings: list[str] = []
    for sensor in ("ir", "sar"):
        metadata = _load_strict_json(
            archive.read(f"payload/{sensor}/training_metadata.json"),
            f"payload/{sensor}/training_metadata.json",
        )
        validated = _validate_incremental_metadata(
            metadata,
            sensor=sensor,
            candidate_digest=str(entries[f"payload/{sensor}/candidate_round_1.pt"]["sha256"]),
            registry=registry,
        )
        validated_models.append(validated)
        if (
            validated["preprocessing"]["evidence"] == "legacy_inferred_raw"
            and "legacy_preprocess_mode_missing" not in warnings
        ):
            warnings.append("legacy_preprocess_mode_missing")
    if len(models) != len(validated_models):
        raise GPUHandoffError("incremental model summary does not match training metadata")
    for summary, validated in zip(models, validated_models):
        if not isinstance(summary, Mapping):
            raise GPUHandoffError("incremental model summary does not match training metadata")
        fields = set(summary)
        if fields not in {_LEGACY_INCREMENTAL_SUMMARY_FIELDS, _INCREMENTAL_SUMMARY_FIELDS}:
            raise GPUHandoffError("incremental model summary does not match training metadata")
        if fields == _LEGACY_INCREMENTAL_SUMMARY_FIELDS and validated["preprocessing"]["evidence"] == "declared":
            raise GPUHandoffError("incremental model summary does not match training metadata")
        if any(summary[field] != validated[field] for field in fields):
            raise GPUHandoffError("incremental model summary does not match training metadata")
    return warnings


def _verify_decision_archive(
    entries: Mapping[str, Mapping[str, Any]],
    models: Sequence[Mapping[str, Any]],
) -> None:
    required = {
        "payload/decision_v2/plan.json",
        "payload/decision_v2/run_report.json",
        "payload/decision_v2/validation_comparison.json",
        "payload/decision_v2/validation_comparison.csv",
        "payload/decision_v2/decision_v2_candidate/model.pth",
        "payload/commands.txt",
    }
    if set(entries) != required:
        raise GPUHandoffError("Decision v2 handoff required files are incomplete")
    expected = [
        {
            "candidate_model_version": "decision_v2_candidate",
            "candidate_sha256": entries[
                "payload/decision_v2/decision_v2_candidate/model.pth"
            ]["sha256"],
        }
    ]
    if list(models) != expected:
        raise GPUHandoffError("decision model summary does not match candidate payload")


def verify_gpu_handoff(
    *,
    archive_path: str | Path,
    output_root: str | Path,
    registry_path: str | Path = _DEFAULT_REGISTRY,
) -> Path:
    """Verify and atomically import a private GPU result archive."""

    archive_file = Path(archive_path).resolve()
    if not archive_file.is_file():
        raise GPUHandoffError(f"handoff archive not found: {archive_file}")
    try:
        with ZipFile(archive_file, "r") as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_MEMBERS:
                raise GPUHandoffError("handoff archive has too many members")
            names: set[str] = set()
            total_size = 0
            for info in infos:
                _validate_raw_local_filename(archive, info)
                _validate_zip_member(info)
                if info.filename in names:
                    raise GPUHandoffError(f"duplicate zip member: {info.filename}")
                names.add(info.filename)
                total_size += info.file_size
            if total_size > _MAX_TOTAL_BYTES:
                raise GPUHandoffError("handoff archive is too large")
            if "handoff_manifest.json" not in names:
                raise GPUHandoffError("handoff_manifest.json is missing")
            manifest = _load_strict_json(
                archive.read("handoff_manifest.json"),
                "handoff_manifest.json",
            )
            profile, bundle_id, file_entries = _validate_manifest_shape(manifest)
            entries = {str(entry["path"]): entry for entry in file_entries}
            if names != {"handoff_manifest.json", *entries}:
                raise GPUHandoffError("zip members do not match handoff manifest")
            for name, entry in entries.items():
                digest = sha256()
                size = 0
                with archive.open(name, "r") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        size += len(chunk)
                        digest.update(chunk)
                if size != entry["size"]:
                    raise GPUHandoffError(f"size mismatch for {name}")
                if digest.hexdigest() != entry["sha256"]:
                    raise GPUHandoffError(f"sha256 mismatch for {name}")
            warnings: list[str] = []
            if profile == "incremental_round_1":
                registry = _load_registry(registry_path)
                warnings = _verify_incremental_archive(
                    archive,
                    entries,
                    manifest["models"],
                    registry,
                )
            else:
                _verify_decision_archive(entries, manifest["models"])

            root = Path(output_root).resolve()
            profile_root = root / profile
            destination = profile_root / bundle_id
            if destination.exists():
                raise GPUHandoffError(f"import destination already exists: {destination}")
            profile_root.mkdir(parents=True, exist_ok=True)
            staging = profile_root / f".{bundle_id}.stage-{uuid4().hex}"
            try:
                staging.mkdir()
                for name in sorted(entries):
                    target = staging.joinpath(*PurePosixPath(name).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name, "r") as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                (staging / "handoff_manifest.json").write_bytes(
                    archive.read("handoff_manifest.json")
                )
                report = {
                    "ok": True,
                    "schema_version": _SCHEMA_VERSION,
                    "profile": profile,
                    "bundle_id": bundle_id,
                    "archive_sha256": _sha256_path(archive_file),
                    "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                    "warnings": warnings,
                }
                (staging / "verification_report.json").write_bytes(_json_bytes(report))
                staging.replace(destination)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            return destination
    except GPUHandoffError:
        raise
    except (BadZipFile, OSError, KeyError) as exc:
        raise GPUHandoffError(f"unable to verify GPU handoff archive: {archive_file}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Package or verify private GPU training results")
    subparsers = parser.add_subparsers(dest="command", required=True)
    pack = subparsers.add_parser("pack", help="create a private handoff ZIP")
    pack.add_argument("--profile", choices=sorted(_PROFILES), required=True)
    pack.add_argument("--source", type=Path, required=True)
    pack.add_argument("--commands-file", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--registry", type=Path, default=_DEFAULT_REGISTRY)
    verify = subparsers.add_parser("verify", help="verify and atomically import a handoff ZIP")
    verify.add_argument("--archive", type=Path, required=True)
    verify.add_argument("--output-root", type=Path, default=Path("artifacts/imported_gpu_runs"))
    verify.add_argument("--registry", type=Path, default=_DEFAULT_REGISTRY)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "pack":
            result = pack_gpu_handoff(
                profile=args.profile,
                source_root=args.source,
                commands_path=args.commands_file,
                output_path=args.output,
                registry_path=args.registry,
            )
        else:
            result = verify_gpu_handoff(
                archive_path=args.archive,
                output_root=args.output_root,
                registry_path=args.registry,
            )
    except GPUHandoffError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "output": str(result)}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
