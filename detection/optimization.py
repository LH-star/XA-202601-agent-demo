"""Frozen candidate definitions for detector performance optimization v1."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Mapping

import yaml

from detection.experiment import (
    DetectionExperimentConfig,
    DetectionExperimentError,
    load_experiment_config,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_VERSION = "detection_optimization_v1"
_SEED = 20260705
_SELECTION_SPLIT = "val"
_MINIMUM_MAP50_GAIN = 0.005
_EXECUTION_DEFAULTS = {"device": "0", "batch": 8, "workers": 4}
_FORMAL_CONFIG_PATHS = {
    "IR": "detection/configs/det_ir_v1.yaml",
    "SAR": "detection/configs/det_sar_v1.yaml",
}
_TOP_LEVEL_KEYS = {
    "version",
    "seed",
    "selection_split",
    "minimum_map50_gain",
    "execution",
    "formal_configs",
    "candidates",
}
_CANDIDATE_KEYS = {
    "candidate_id",
    "sensor_type",
    "process_version",
    "data_yaml",
    "epochs",
    "run_name",
    "output_root",
}
_EXPECTED_CANDIDATES = (
    {
        "candidate_id": "det_ir_raw_e50_candidate",
        "sensor_type": "IR",
        "process_version": "raw",
        "data_yaml": "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "epochs": 50,
        "run_name": "det_ir_raw_e50_candidate",
        "output_root": "artifacts/models/detection_candidates/det_ir_raw_e50_candidate",
    },
    {
        "candidate_id": "det_ir_raw_e100_candidate",
        "sensor_type": "IR",
        "process_version": "raw",
        "data_yaml": "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "epochs": 100,
        "run_name": "det_ir_raw_e100_candidate",
        "output_root": "artifacts/models/detection_candidates/det_ir_raw_e100_candidate",
    },
    {
        "candidate_id": "det_sar_raw_e50_candidate",
        "sensor_type": "SAR",
        "process_version": "raw",
        "data_yaml": "artifacts/yolo_dataset/views/sar/dataset.yaml",
        "epochs": 50,
        "run_name": "det_sar_raw_e50_candidate",
        "output_root": "artifacts/models/detection_candidates/det_sar_raw_e50_candidate",
    },
    {
        "candidate_id": "det_sar_denoise_light_e50_candidate",
        "sensor_type": "SAR",
        "process_version": "denoise_light",
        "data_yaml": "artifacts/yolo_dataset_denoise_light/views/sar/dataset.yaml",
        "epochs": 50,
        "run_name": "det_sar_denoise_light_e50_candidate",
        "output_root": (
            "artifacts/models/detection_candidates/"
            "det_sar_denoise_light_e50_candidate"
        ),
    },
)


class DetectionOptimizationError(ValueError):
    """Raised when the detector optimization matrix violates its frozen contract."""


@dataclass(frozen=True, slots=True)
class CandidateDefinition:
    candidate_id: str
    sensor_type: str
    process_version: str
    data_yaml: Path
    epochs: int
    run_name: str
    output_root: Path


@dataclass(frozen=True, slots=True)
class OptimizationMatrix:
    source_path: Path
    version: str
    seed: int
    selection_split: str
    minimum_map50_gain: float
    device: str
    batch: int
    workers: int
    formal_configs: dict[str, Path]
    candidates: tuple[CandidateDefinition, ...]


def _mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise DetectionOptimizationError(f"{name} must be a mapping")
    return dict(value)


def _exact_keys(raw: Mapping[str, object], expected: set[str], name: str) -> None:
    if set(raw) != expected:
        raise DetectionOptimizationError(f"{name} must define exactly: {', '.join(sorted(expected))}")


def _text(raw: Mapping[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DetectionOptimizationError(f"{key} must be a non-empty string")
    return value.strip()


def _integer(
    raw: Mapping[str, object],
    key: str,
    *,
    positive: bool,
) -> int:
    value = raw.get(key)
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        kind = "positive" if positive else "non-negative"
        raise DetectionOptimizationError(f"{key} must be a {kind} integer")
    return value


def _repository_path(raw: Mapping[str, object], key: str) -> Path:
    value = _text(raw, key)
    relative = Path(value)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise DetectionOptimizationError(f"{key} must be a repository-relative path")
    resolved = (REPOSITORY_ROOT / relative).resolve()
    if not resolved.is_relative_to(REPOSITORY_ROOT.resolve()):
        raise DetectionOptimizationError(f"{key} must be a repository-relative path")
    return resolved


def _source_path(path: Path) -> Path:
    source = path if path.is_absolute() else REPOSITORY_ROOT / path
    return source.resolve()


class _NoDuplicateSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects repeated mapping keys at every depth."""


def _construct_no_duplicate_mapping(
    loader: _NoDuplicateSafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in mapping:
                raise yaml.YAMLError(f"duplicate mapping key: {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        except TypeError as exc:
            raise yaml.YAMLError(f"unhashable mapping key: {key!r}") from exc
    return mapping


_NoDuplicateSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_no_duplicate_mapping,
)


def _load_yaml(path: Path) -> dict[str, object]:
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DetectionOptimizationError(
            f"cannot read optimization matrix: {path}: {exc}"
        ) from exc
    try:
        raw = yaml.load(source, Loader=_NoDuplicateSafeLoader)
    except (yaml.YAMLError, ValueError) as exc:
        raise DetectionOptimizationError(
            f"cannot read optimization matrix: {path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise DetectionOptimizationError("optimization matrix must be a mapping")
    return dict(raw)


def _execution(raw: Mapping[str, object]) -> tuple[str, int, int]:
    execution = _mapping(raw.get("execution"), "execution")
    _exact_keys(execution, set(_EXECUTION_DEFAULTS), "execution")
    device = _text(execution, "device")
    batch = _integer(execution, "batch", positive=True)
    workers = _integer(execution, "workers", positive=False)
    actual = {"device": device, "batch": batch, "workers": workers}
    for field, expected in _EXECUTION_DEFAULTS.items():
        if actual[field] != expected:
            raise DetectionOptimizationError(
                f"execution.{field} must be {expected!r}"
            )
    return device, batch, workers


def _canonical_formal_configs() -> dict[str, Path]:
    return {
        sensor: (REPOSITORY_ROOT / path).resolve()
        for sensor, path in _FORMAL_CONFIG_PATHS.items()
    }


def _formal_configs(raw: Mapping[str, object]) -> dict[str, Path]:
    values = _mapping(raw.get("formal_configs"), "formal_configs")
    if set(values) != set(_FORMAL_CONFIG_PATHS):
        raise DetectionOptimizationError("formal_configs must define exactly IR and SAR")
    result = {sensor: _repository_path(values, sensor) for sensor in _FORMAL_CONFIG_PATHS}
    expected = _canonical_formal_configs()
    if result != expected:
        raise DetectionOptimizationError("formal_configs must reference the frozen IR and SAR configs")
    return result


def _require_canonical_formal_configs(formal_configs: Mapping[str, Path]) -> None:
    if dict(formal_configs) != _canonical_formal_configs():
        raise DetectionOptimizationError(
            "formal_configs must reference the frozen IR and SAR configs"
        )


def _candidate(raw_value: object, index: int) -> CandidateDefinition:
    raw = _mapping(raw_value, f"candidates[{index}]")
    _exact_keys(raw, _CANDIDATE_KEYS, f"candidates[{index}]")
    candidate_id = _text(raw, "candidate_id")
    sensor_type = _text(raw, "sensor_type")
    if sensor_type not in _FORMAL_CONFIG_PATHS:
        raise DetectionOptimizationError("sensor_type must be IR or SAR")
    process_version = _text(raw, "process_version")
    if process_version not in {"raw", "denoise_light"}:
        raise DetectionOptimizationError("process_version must be raw or denoise_light")
    return CandidateDefinition(
        candidate_id=candidate_id,
        sensor_type=sensor_type,
        process_version=process_version,
        data_yaml=_repository_path(raw, "data_yaml"),
        epochs=_integer(raw, "epochs", positive=True),
        run_name=_text(raw, "run_name"),
        output_root=_repository_path(raw, "output_root"),
    )


def _require_unique(candidates: tuple[CandidateDefinition, ...], field: str) -> None:
    values = [getattr(candidate, field) for candidate in candidates]
    if len(values) != len(set(values)):
        raise DetectionOptimizationError(f"candidate {field} values must be unique")


def _paths_overlap(first: Path, second: Path) -> bool:
    return (
        first == second
        or first.is_relative_to(second)
        or second.is_relative_to(first)
    )


def _formal_outputs(formal_configs: Mapping[str, Path]) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    for sensor, config_path in formal_configs.items():
        try:
            formal = load_experiment_config(config_path)
        except DetectionExperimentError as exc:
            raise DetectionOptimizationError(f"invalid formal config for {sensor}: {exc}") from exc
        if formal.sensor_type != sensor:
            raise DetectionOptimizationError(
                f"formal config for {sensor} declares sensor_type {formal.sensor_type}"
            )
        outputs[sensor] = formal.output_root.resolve()
    return outputs


def _validate_candidates(
    candidates: tuple[CandidateDefinition, ...],
    formal_outputs: Mapping[str, Path],
) -> None:
    if len(candidates) != len(_EXPECTED_CANDIDATES):
        raise DetectionOptimizationError("candidate matrix must contain exactly four candidates")
    for field in ("candidate_id", "run_name", "output_root"):
        _require_unique(candidates, field)

    core = tuple(
        (candidate.candidate_id, candidate.sensor_type, candidate.process_version, candidate.epochs)
        for candidate in candidates
    )
    expected_core = tuple(
        (item["candidate_id"], item["sensor_type"], item["process_version"], item["epochs"])
        for item in _EXPECTED_CANDIDATES
    )
    if core != expected_core:
        raise DetectionOptimizationError("candidate matrix identity mapping does not match v1")

    for candidate in candidates:
        if any(
            _paths_overlap(candidate.output_root, formal_output)
            for formal_output in formal_outputs.values()
        ):
            raise DetectionOptimizationError(
                f"candidate output_root collides with a formal output: {candidate.candidate_id}"
            )
        if candidate.candidate_id not in candidate.run_name:
            raise DetectionOptimizationError("run_name must contain candidate_id")
        if candidate.candidate_id not in candidate.output_root.parts:
            raise DetectionOptimizationError("output_root must contain candidate_id")

    actual = tuple(
        {
            "candidate_id": candidate.candidate_id,
            "sensor_type": candidate.sensor_type,
            "process_version": candidate.process_version,
            "data_yaml": candidate.data_yaml.relative_to(REPOSITORY_ROOT).as_posix(),
            "epochs": candidate.epochs,
            "run_name": candidate.run_name,
            "output_root": candidate.output_root.relative_to(REPOSITORY_ROOT).as_posix(),
        }
        for candidate in candidates
    )
    if actual != _EXPECTED_CANDIDATES:
        raise DetectionOptimizationError("candidate matrix does not match the frozen v1 definitions")


def load_optimization_matrix(path: Path) -> OptimizationMatrix:
    """Load the fixed validation-only candidate matrix without reading datasets."""
    source_path = _source_path(Path(path))
    raw = _load_yaml(source_path)
    _exact_keys(raw, _TOP_LEVEL_KEYS, "optimization matrix")

    version = _text(raw, "version")
    if version != _VERSION:
        raise DetectionOptimizationError(f"version must be {_VERSION}")
    seed = _integer(raw, "seed", positive=True)
    if seed != _SEED:
        raise DetectionOptimizationError(f"seed must be {_SEED}")
    selection_split = _text(raw, "selection_split")
    if selection_split != _SELECTION_SPLIT:
        raise DetectionOptimizationError("selection_split must be val")
    raw_minimum_map50_gain = raw.get("minimum_map50_gain")
    if isinstance(raw_minimum_map50_gain, bool) or not isinstance(
        raw_minimum_map50_gain, (int, float)
    ):
        raise DetectionOptimizationError(
            f"minimum_map50_gain must be {_MINIMUM_MAP50_GAIN}"
        )
    try:
        minimum_map50_gain = float(raw_minimum_map50_gain)
    except OverflowError as exc:
        raise DetectionOptimizationError(
            f"minimum_map50_gain must be {_MINIMUM_MAP50_GAIN}"
        ) from exc
    if (
        not math.isfinite(minimum_map50_gain)
        or minimum_map50_gain != _MINIMUM_MAP50_GAIN
    ):
        raise DetectionOptimizationError(
            f"minimum_map50_gain must be {_MINIMUM_MAP50_GAIN}"
        )

    device, batch, workers = _execution(raw)
    formal_configs = _formal_configs(raw)
    raw_candidates = raw.get("candidates")
    if not isinstance(raw_candidates, list):
        raise DetectionOptimizationError("candidates must be a list")
    candidates = tuple(
        _candidate(candidate, index) for index, candidate in enumerate(raw_candidates)
    )
    _validate_candidates(candidates, _formal_outputs(formal_configs))

    return OptimizationMatrix(
        source_path=source_path,
        version=version,
        seed=seed,
        selection_split=selection_split,
        minimum_map50_gain=minimum_map50_gain,
        device=device,
        batch=batch,
        workers=workers,
        formal_configs=formal_configs,
        candidates=candidates,
    )


def build_candidate_config(
    matrix: OptimizationMatrix,
    candidate_id: str,
) -> DetectionExperimentConfig:
    """Build one isolated candidate from its strict formal sensor config."""
    _require_canonical_formal_configs(matrix.formal_configs)
    definition = next(
        (
            candidate
            for candidate in matrix.candidates
            if candidate.candidate_id == candidate_id
        ),
        None,
    )
    if definition is None:
        raise DetectionOptimizationError(f"unknown candidate_id: {candidate_id}")

    try:
        formal = load_experiment_config(matrix.formal_configs[definition.sensor_type])
    except (KeyError, DetectionExperimentError) as exc:
        raise DetectionOptimizationError(
            f"cannot load formal config for candidate {candidate_id}: {exc}"
        ) from exc
    if formal.sensor_type != definition.sensor_type:
        raise DetectionOptimizationError(
            f"formal config sensor does not match candidate_id: {candidate_id}"
        )
    return replace(
        formal,
        source_path=matrix.source_path,
        process_version=definition.process_version,
        data_path=definition.data_yaml,
        epochs=definition.epochs,
        run_name=definition.run_name,
        output_root=definition.output_root,
        device=matrix.device,
        batch=matrix.batch,
        workers=matrix.workers,
    )
