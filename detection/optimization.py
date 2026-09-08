"""Frozen candidate definitions for detector performance optimization v1."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import sys
import tempfile
from typing import Callable, Mapping, Sequence

from PIL import Image
import yaml

from detection.experiment import (
    DetectionExperimentConfig,
    DetectionExperimentError,
    TrainResult,
    load_experiment_config,
    train_detector,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_VERSION = "detection_optimization_v1"
_SEED = 20260705
_SELECTION_SPLIT = "val"
_MINIMUM_MAP50_GAIN = 0.005
_EXECUTION_DEFAULTS = {"device": "0", "batch": 8, "workers": 4}
_SPLITS = ("train", "val", "test")
_FORMAL_SENSOR_COUNTS = {
    "IR": {"train": 380, "val": 77, "test": 83},
    "SAR": {"train": 160, "val": 27, "test": 23},
}
_FORMAL_RUN_PROJECT = "artifacts/runs/detection"
_CANDIDATE_OUTPUT_PARENT = "artifacts/models/detection_candidates"
_OPTIMIZATION_LOCK_DIRECTORY = "artifacts/optimization_locks"
_MATRIX_COMMAND_PATH = "detection/configs/detection_optimization_v1.yaml"
_FORMAL_CONFIG_PATHS = {
    "IR": "detection/configs/det_ir_v1.yaml",
    "SAR": "detection/configs/det_sar_v1.yaml",
}
_APPROVED_LEGACY_PROCESSED_METADATA_HASHES = {
    "det_sar_denoise_light_e50_candidate": {
        "augmentation_report_sha256": {
            "e35434ef33968048f81a48d84bebcb3b1d97f326acac85778b8014731ea1b057"
        },
        "split_manifest_json_sha256": {
            "b57b5c5ccd80e4fe38ff9fb72e0d803843610527bdb4aafb0d0837ecbbb5bb8a"
        },
    },
}
_FROZEN_SPLIT_CONFIG = "configs/data_split_v1.yaml"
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


@dataclass(slots=True)
class _CandidateLock:
    candidate_id: str
    path: Path
    descriptor: int
    metadata: os.stat_result
    parent_descriptor: int | None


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


@dataclass(frozen=True, slots=True)
class _FrozenDatasetRecord:
    filename: str
    split: str
    sensor_type: str
    image_sha256: str
    label_sha256: str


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


def _relative_repository_path(path: Path, name: str) -> str:
    try:
        return path.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError as exc:
        raise DetectionOptimizationError(f"{name} must remain inside the repository") from exc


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
        expected_output = (
            REPOSITORY_ROOT
            / "artifacts/models/detection"
            / f"{formal.detector_id}_v1"
        )
        if formal.output_root != expected_output:
            raise DetectionOptimizationError(
                f"formal model directory for {sensor} must remain "
                f"{expected_output.relative_to(REPOSITORY_ROOT).as_posix()}"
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
            "data_yaml": _relative_repository_path(candidate.data_yaml, "data_yaml"),
            "epochs": candidate.epochs,
            "run_name": candidate.run_name,
            "output_root": _relative_repository_path(candidate.output_root, "output_root"),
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


def _sha256(path: Path, name: str) -> str:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError as exc:
        raise DetectionOptimizationError(f"cannot hash {name}: {path}: {exc}") from exc


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _load_frozen_dataset_manifest() -> dict[str, _FrozenDatasetRecord]:
    manifest_path = REPOSITORY_ROOT / "docs/base_split_manifest.csv"
    if not manifest_path.is_file():
        raise DetectionOptimizationError(
            f"frozen base split manifest does not exist: {manifest_path}"
        )
    if not manifest_path.resolve().is_relative_to(REPOSITORY_ROOT.resolve()):
        raise DetectionOptimizationError(
            f"frozen base split manifest has a symlink escape: {manifest_path}"
        )
    required = {
        "filename",
        "split",
        "sensor_type",
        "image_sha256",
        "label_sha256",
    }
    try:
        with manifest_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or ()):
                raise DetectionOptimizationError(
                    "frozen base split manifest has missing required fields"
                )
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DetectionOptimizationError(
            f"cannot read frozen base split manifest: {manifest_path}"
        ) from exc

    records: dict[str, _FrozenDatasetRecord] = {}
    counts = {
        sensor: {split: 0 for split in _SPLITS}
        for sensor in _FORMAL_SENSOR_COUNTS
    }
    for row in rows:
        filename = row.get("filename")
        split = row.get("split")
        sensor_type = row.get("sensor_type")
        image_sha256 = row.get("image_sha256")
        label_sha256 = row.get("label_sha256")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
        ):
            raise DetectionOptimizationError(
                "frozen base split manifest contains an invalid filename"
            )
        if split not in _SPLITS:
            raise DetectionOptimizationError(
                f"frozen base split manifest contains an invalid split: {split!r}"
            )
        if sensor_type not in _FORMAL_SENSOR_COUNTS:
            raise DetectionOptimizationError(
                f"frozen base split manifest contains an invalid sensor: {sensor_type!r}"
            )
        if not _valid_sha256(image_sha256) or not _valid_sha256(label_sha256):
            raise DetectionOptimizationError(
                f"frozen base split manifest contains an invalid SHA256: {filename}"
            )
        if filename in records:
            raise DetectionOptimizationError(
                f"frozen base split manifest contains a duplicate filename: {filename}"
            )
        records[filename] = _FrozenDatasetRecord(
            filename=filename,
            split=split,
            sensor_type=sensor_type,
            image_sha256=image_sha256,
            label_sha256=label_sha256,
        )
        counts[sensor_type][split] += 1
    if counts != _FORMAL_SENSOR_COUNTS:
        raise DetectionOptimizationError(
            "frozen base split manifest counts do not match the formal sensor counts"
        )
    return records


def _content_evidence(
    dataset_root: Path,
    selected: Mapping[str, Sequence[tuple[Path, Path]]],
) -> dict[str, object]:
    image_digest = hashlib.sha256()
    label_digest = hashlib.sha256()
    sample_count = 0
    for split in _SPLITS:
        for image, label in sorted(
            selected[split], key=lambda pair: pair[0].relative_to(dataset_root).as_posix()
        ):
            relative_image = image.relative_to(dataset_root).as_posix()
            relative_label = label.relative_to(dataset_root).as_posix()
            image_digest.update(
                f"{split}\0{relative_image}\0{_sha256(image, 'dataset image')}\n".encode(
                    "utf-8"
                )
            )
            label_digest.update(
                f"{split}\0{relative_label}\0{_sha256(label, 'dataset label')}\n".encode(
                    "utf-8"
                )
            )
            sample_count += 1
    return {
        "sample_count": sample_count,
        "image_content_sha256": image_digest.hexdigest(),
        "label_content_sha256": label_digest.hexdigest(),
    }


def _resolved_strict_child(path: Path, parent: Path, name: str) -> Path:
    repository = REPOSITORY_ROOT.resolve()
    resolved_parent = parent.resolve()
    if resolved_parent == repository or not resolved_parent.is_relative_to(repository):
        raise DetectionOptimizationError(f"{name} parent has a symlink escape: {parent}")
    resolved = path.resolve()
    if resolved == resolved_parent or not resolved.is_relative_to(resolved_parent):
        raise DetectionOptimizationError(f"{name} must remain strictly under {parent}")
    return resolved


def _validate_candidate_output_paths(
    candidates: Sequence[CandidateDefinition],
    formal_outputs: Mapping[str, Path],
) -> None:
    parent = REPOSITORY_ROOT / _CANDIDATE_OUTPUT_PARENT
    resolved_outputs: list[tuple[str, Path]] = []
    for definition in candidates:
        if not isinstance(definition.output_root, Path):
            raise DetectionOptimizationError("candidate output_root must be a path")
        resolved_candidate = definition.output_root.resolve()
        if any(
            _paths_overlap(resolved_candidate, formal.resolve())
            for formal in formal_outputs.values()
        ):
            raise DetectionOptimizationError(
                f"candidate output_root overlaps a formal model directory: "
                f"{definition.candidate_id}"
            )
        resolved = _resolved_strict_child(
            definition.output_root,
            parent,
            "candidate output_root",
        )
        resolved_outputs.append((definition.candidate_id, resolved))
    for index, (candidate_id, output) in enumerate(resolved_outputs):
        if any(_paths_overlap(output, other) for _, other in resolved_outputs[index + 1 :]):
            raise DetectionOptimizationError(
                f"candidate output_root values overlap: {candidate_id}"
            )


def _validate_runtime_matrix(matrix: OptimizationMatrix) -> None:
    if not isinstance(matrix, OptimizationMatrix):
        raise DetectionOptimizationError("matrix must be an OptimizationMatrix")
    _require_canonical_formal_configs(matrix.formal_configs)
    formal_outputs = _formal_outputs(matrix.formal_configs)
    _validate_candidate_output_paths(matrix.candidates, formal_outputs)
    _validate_candidates(matrix.candidates, formal_outputs)
    try:
        current = load_optimization_matrix(matrix.source_path)
    except DetectionOptimizationError as exc:
        raise DetectionOptimizationError(f"matrix failed operation-time validation: {exc}") from exc
    if current != matrix:
        raise DetectionOptimizationError("matrix changed after load")


def _validate_candidate_contract(
    candidate: DetectionExperimentConfig,
    definition: CandidateDefinition,
    formal_outputs: Mapping[str, Path],
) -> None:
    expected_detector = {"IR": "det_ir", "SAR": "det_sar"}
    if candidate.seed != _SEED:
        raise DetectionOptimizationError(f"candidate seed must be {_SEED}: {definition.candidate_id}")
    if candidate.base_model != "yolov8n.pt":
        raise DetectionOptimizationError(
            f"candidate base_model must be 'yolov8n.pt': {definition.candidate_id}"
        )
    if candidate.model_input_size != 640:
        raise DetectionOptimizationError(
            f"candidate model_input_size must be 640: {definition.candidate_id}"
        )
    if candidate.sensor_type not in expected_detector:
        raise DetectionOptimizationError(
            f"candidate sensor_type must be IR or SAR: {definition.candidate_id}"
        )
    if candidate.detector_id != expected_detector[candidate.sensor_type]:
        raise DetectionOptimizationError(
            f"candidate detector_id does not match sensor_type: {definition.candidate_id}"
        )
    if candidate.expected_split_counts != _FORMAL_SENSOR_COUNTS[candidate.sensor_type]:
        raise DetectionOptimizationError(
            f"candidate split counts do not match the formal sensor counts: "
            f"{definition.candidate_id}"
        )
    expected_run_project = REPOSITORY_ROOT / _FORMAL_RUN_PROJECT
    if candidate.run_project != expected_run_project:
        raise DetectionOptimizationError(
            f"candidate run_project must remain {_FORMAL_RUN_PROJECT}: "
            f"{definition.candidate_id}"
        )
    _resolved_strict_child(
        candidate.run_project,
        REPOSITORY_ROOT / "artifacts/runs",
        "candidate run_project",
    )
    if candidate.run_name != definition.run_name or definition.candidate_id not in candidate.run_name:
        raise DetectionOptimizationError(
            f"candidate run_name must be unique and contain candidate_id: "
            f"{definition.candidate_id}"
        )
    _validate_candidate_output_paths((definition,), formal_outputs)


def _load_dataset_yaml(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise DetectionOptimizationError(f"dataset YAML does not exist: {path}")
    try:
        source = path.read_text(encoding="utf-8")
        loaded = yaml.load(source, Loader=_NoDuplicateSafeLoader)
    except (OSError, UnicodeError, yaml.YAMLError, ValueError) as exc:
        raise DetectionOptimizationError(f"cannot read dataset YAML: {path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise DetectionOptimizationError(f"dataset YAML must be a mapping: {path}")
    return dict(loaded)


def _frozen_class_names() -> tuple[str, ...]:
    path = REPOSITORY_ROOT / _FROZEN_SPLIT_CONFIG
    config = _load_dataset_yaml(path)
    classes = config.get("classes")
    if (
        not isinstance(classes, list)
        or not classes
        or any(not isinstance(name, str) or not name for name in classes)
        or len(set(classes)) != len(classes)
    ):
        raise DetectionOptimizationError(
            "frozen class configuration must contain unique non-empty classes"
        )
    return tuple(classes)


def _dataset_class_names(dataset: Mapping[str, object]) -> tuple[str, ...]:
    value = dataset.get("names")
    if isinstance(value, list):
        entries = list(enumerate(value))
    elif isinstance(value, dict):
        entries = list(value.items())
        if [key for key, _name in entries] != list(range(len(entries))):
            raise DetectionOptimizationError(
                "dataset YAML names keys must be ordered and contiguous from zero"
            )
    else:
        raise DetectionOptimizationError("dataset YAML names must be a list or mapping")

    names: list[str] = []
    for key, name in entries:
        if isinstance(key, bool) or not isinstance(key, int):
            raise DetectionOptimizationError("dataset YAML names keys must be integers")
        if not isinstance(name, str) or not name:
            raise DetectionOptimizationError(
                "dataset YAML names values must be non-empty strings"
            )
        names.append(name)
    if not names or len(set(names)) != len(names):
        raise DetectionOptimizationError("dataset YAML names must be unique")
    return tuple(names)


def _class_mapping_evidence(
    dataset: Mapping[str, object], dataset_path: Path
) -> dict[str, str]:
    names = _dataset_class_names(dataset)
    canonical_names = _frozen_class_names()
    if names != canonical_names:
        raise DetectionOptimizationError(
            "dataset YAML names do not match the frozen class order"
        )
    nc = dataset.get("nc")
    if nc is not None and (
        isinstance(nc, bool) or not isinstance(nc, int) or nc != len(names)
    ):
        raise DetectionOptimizationError(
            "dataset YAML nc does not match the frozen class count"
        )
    encoded_names = json.dumps(
        list(canonical_names),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "dataset_yaml_sha256": _sha256(dataset_path, "candidate dataset YAML"),
        "class_mapping_sha256": hashlib.sha256(encoded_names).hexdigest(),
    }


def _yolo_dataset_root(dataset: Mapping[str, object], yaml_path: Path) -> Path:
    raw_path = dataset.get("path")
    if raw_path is None:
        return yaml_path.parent.resolve()
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise DetectionOptimizationError("dataset YAML path must be a non-empty string")
    path = Path(raw_path.strip())
    if path.is_absolute():
        return path.resolve()
    return (REPOSITORY_ROOT / path).resolve()


def _yolo_split_source(
    dataset_root: Path,
    value: object,
    split: str,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise DetectionOptimizationError(f"dataset YAML missing {split} list")
    path = Path(value.strip())
    return (path if path.is_absolute() else dataset_root / path).resolve()


def _yolo_list_entry_path(entry: str, list_path: Path) -> Path:
    if entry.startswith("./") or entry.startswith(".\\"):
        return (list_path.parent / entry[2:]).resolve()
    path = Path(entry)
    return (path if path.is_absolute() else REPOSITORY_ROOT / path).resolve()


def _read_split_entries(list_path: Path, split: str) -> list[str]:
    try:
        lines = list_path.read_text(encoding="utf-8").strip().splitlines()
    except (OSError, UnicodeError) as exc:
        raise DetectionOptimizationError(f"cannot read {split} list: {list_path}") from exc
    if any(not line for line in lines):
        raise DetectionOptimizationError(f"{split} list contains an empty path")
    return lines


def _canonical_dataset_root(candidate: DetectionExperimentConfig) -> Path:
    if candidate.process_version == "raw":
        lexical_root = REPOSITORY_ROOT / "artifacts/yolo_dataset"
    else:
        lexical_root = REPOSITORY_ROOT / "artifacts/yolo_dataset_denoise_light"
    root = _resolved_strict_child(
        lexical_root,
        REPOSITORY_ROOT / "artifacts",
        "dataset root",
    )
    expected_yaml = root / "views" / candidate.sensor_type.lower() / "dataset.yaml"
    if not candidate.data_path.resolve().is_relative_to(root):
        raise DetectionOptimizationError(
            f"candidate dataset YAML has a symlink escape: {candidate.data_path}"
        )
    if candidate.data_path.resolve() != expected_yaml.resolve():
        raise DetectionOptimizationError(
            f"candidate data_path is not the canonical {candidate.sensor_type} view"
        )
    return root


def _canonical_split_directory(dataset_root: Path, kind: str, split: str) -> Path:
    directory = dataset_root / kind / split
    resolved = directory.resolve()
    if resolved != directory or not resolved.is_relative_to(dataset_root):
        singular = "image" if kind == "images" else "label"
        raise DetectionOptimizationError(
            f"dataset {singular} {split} directory has a symlink escape: {directory}"
        )
    return resolved


def _validate_dataset_view(
    candidate: DetectionExperimentConfig,
) -> tuple[dict[str, list[tuple[Path, Path]]], dict[str, str]]:
    dataset_root = _canonical_dataset_root(candidate)
    dataset_path = candidate.data_path.resolve()
    dataset = _load_dataset_yaml(dataset_path)
    class_evidence = _class_mapping_evidence(dataset, dataset_path)
    yolo_root = _yolo_dataset_root(dataset, dataset_path)
    selected: dict[str, list[tuple[Path, Path]]] = {split: [] for split in _SPLITS}
    seen: dict[Path, str] = {}
    for split in _SPLITS:
        list_path = _yolo_split_source(yolo_root, dataset.get(split), split)
        expected_list = dataset_path.parent / f"{split}.txt"
        resolved_view = dataset_path.parent.resolve()
        if not expected_list.resolve().is_relative_to(resolved_view):
            raise DetectionOptimizationError(
                f"candidate {split}.txt has a symlink escape: {expected_list}"
            )
        if list_path != expected_list.resolve() or not list_path.is_file():
            raise DetectionOptimizationError(
                f"candidate dataset must provide canonical {split}.txt: {expected_list}"
            )
        entries = _read_split_entries(list_path, split)
        expected_count = _FORMAL_SENSOR_COUNTS[candidate.sensor_type][split]
        if len(entries) != expected_count:
            raise DetectionOptimizationError(
                f"{split} count mismatch: expected {expected_count}, got {len(entries)}"
            )
        expected_image_parent = _canonical_split_directory(
            dataset_root, "images", split
        )
        expected_label_parent = _canonical_split_directory(
            dataset_root, "labels", split
        )
        expected_labels: list[Path] = []
        for entry in entries:
            image = _yolo_list_entry_path(entry, list_path)
            previous_split = seen.get(image)
            if previous_split == split:
                raise DetectionOptimizationError(f"duplicate dataset image path: {image}")
            if previous_split is not None:
                raise DetectionOptimizationError(
                    f"cross-split leakage for dataset image: {image}"
                )
            seen[image] = split
            if not image.is_relative_to(expected_image_parent):
                raise DetectionOptimizationError(
                    f"dataset image path escapes the canonical {split} directory: {image}"
                )
            if not image.is_file():
                raise DetectionOptimizationError(f"dataset image does not exist: {image}")
            relative = image.relative_to(expected_image_parent)
            label = (expected_label_parent / relative).with_suffix(".txt").resolve()
            if not label.is_relative_to(expected_label_parent):
                raise DetectionOptimizationError(
                    f"dataset label has a symlink escape: {label}"
                )
            expected_labels.append(label)
            selected[split].append((image, label))

        missing_labels = [path for path in expected_labels if not path.is_file()]
        if missing_labels:
            try:
                image_stems = {
                    path.stem
                    for path in expected_image_parent.iterdir()
                    if path.is_file()
                }
                orphan_labels = [
                    path
                    for path in expected_label_parent.glob("*.txt")
                    if path.is_file() and path.stem not in image_stems
                ]
            except OSError as exc:
                raise DetectionOptimizationError(
                    f"cannot inspect dataset labels: {expected_label_parent}"
                ) from exc
            if orphan_labels:
                raise DetectionOptimizationError(
                    f"image-label stem mismatch: {missing_labels[0]}"
                )
            raise DetectionOptimizationError(
                f"dataset label does not exist: {missing_labels[0]}"
            )
    return selected, class_evidence


def _validate_raw_dataset_manifest(
    dataset_root: Path,
    sensor_type: str,
    selected: Mapping[str, Sequence[tuple[Path, Path]]],
    frozen_records: Mapping[str, _FrozenDatasetRecord],
) -> dict[str, object]:
    selected_filenames: set[str] = set()
    for split in _SPLITS:
        for image, label in selected[split]:
            record = frozen_records.get(image.name)
            if record is None or record.sensor_type != sensor_type:
                raise DetectionOptimizationError(
                    f"raw manifest membership mismatch: {image.name}"
                )
            if record.split != split:
                raise DetectionOptimizationError(
                    f"raw manifest split mismatch: {image.name}"
                )
            selected_filenames.add(image.name)
            if _sha256(image, "raw image") != record.image_sha256:
                raise DetectionOptimizationError(f"raw image SHA256 mismatch: {image}")
            if _sha256(label, "raw label") != record.label_sha256:
                raise DetectionOptimizationError(f"raw label SHA256 mismatch: {label}")

    expected_filenames = {
        record.filename
        for record in frozen_records.values()
        if record.sensor_type == sensor_type
    }
    if selected_filenames != expected_filenames:
        raise DetectionOptimizationError(
            f"raw manifest membership does not match the {sensor_type} view"
        )
    return _content_evidence(dataset_root, selected)


def _manifest_path(
    dataset_root: Path,
    value: str | None,
    field: str,
    split: str,
) -> Path:
    if not isinstance(value, str) or not value:
        raise DetectionOptimizationError(f"processed manifest missing {field}")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise DetectionOptimizationError(f"processed manifest {field} must be portable")
    resolved = (dataset_root / path).resolve()
    expected_parent = (dataset_root / ("images" if field == "image_path" else "labels") / split).resolve()
    if not resolved.is_relative_to(expected_parent):
        raise DetectionOptimizationError(f"processed manifest {field} escapes {split}")
    return resolved


_REPORT_MODE_VALUE = r"[a-z][a-z0-9_]*"


def _validate_augmentation_report(
    path: Path,
    candidate: DetectionExperimentConfig,
) -> str:
    try:
        content = path.read_bytes()
        lines = content.decode("utf-8").splitlines()
    except UnicodeError as exc:
        raise DetectionOptimizationError(
            f"cannot read augmentation_report.md as UTF-8: {path}"
        ) from exc
    except OSError as exc:
        raise DetectionOptimizationError(
            f"cannot read augmentation_report.md: {path}"
        ) from exc

    modes: dict[str, str] = {}
    for field in ("Mode", "IR mode", "SAR mode"):
        prefix = f"{field}:"
        matching_lines = [line for line in lines if line.startswith(prefix)]
        pattern = rf"{re.escape(field)}: `({_REPORT_MODE_VALUE})`"
        if any(re.fullmatch(pattern, line) is None for line in matching_lines):
            raise DetectionOptimizationError(
                f"augmentation_report.md has malformed {field} field"
            )
        if len(matching_lines) != 1:
            raise DetectionOptimizationError(
                f"augmentation_report.md must contain exactly one {field} field"
            )
        match = re.fullmatch(pattern, matching_lines[0])
        assert match is not None
        modes[field] = match.group(1)

    headings: dict[str, str] = {}
    for sensor in ("IR", "SAR"):
        prefix = f"### {sensor} /"
        matching_lines = [line for line in lines if line.startswith(prefix)]
        pattern = rf"### {sensor} / ({_REPORT_MODE_VALUE})"
        if any(re.fullmatch(pattern, line) is None for line in matching_lines):
            raise DetectionOptimizationError(
                f"augmentation_report.md has malformed {sensor} heading"
            )
        if len(matching_lines) != 1:
            raise DetectionOptimizationError(
                f"augmentation_report.md must contain exactly one {sensor} heading"
            )
        match = re.fullmatch(pattern, matching_lines[0])
        assert match is not None
        headings[sensor] = match.group(1)
        if headings[sensor] != modes[f"{sensor} mode"]:
            raise DetectionOptimizationError(
                f"augmentation_report.md {sensor} heading does not match its mode field"
            )

    effective_mode = modes[f"{candidate.sensor_type} mode"]
    if effective_mode != candidate.process_version:
        raise DetectionOptimizationError(
            f"augmentation_report.md {candidate.sensor_type} mode must equal "
            f"candidate process_version {candidate.process_version}"
        )
    return hashlib.sha256(content).hexdigest()


def _validate_processed_manifest(
    dataset_root: Path,
    candidate: DetectionExperimentConfig,
    selected: Mapping[str, Sequence[tuple[Path, Path]]],
    frozen_records: Mapping[str, _FrozenDatasetRecord],
) -> dict[str, object]:
    sensor_type = candidate.sensor_type
    metadata = (
        dataset_root / "split_manifest.csv",
        dataset_root / "split_manifest.json",
        dataset_root / "augmentation_report.md",
    )
    for path in metadata:
        if not path.is_file():
            raise DetectionOptimizationError(f"processed dataset requires {path.name}: {path}")
        if not path.resolve().is_relative_to(dataset_root.resolve()):
            raise DetectionOptimizationError(
                f"processed dataset metadata has a symlink escape: {path}"
            )
    report_sha256 = _validate_augmentation_report(metadata[2], candidate)

    manifest_path = metadata[0]
    required = {
        "image_path",
        "label_path",
        "filename",
        "split",
        "sensor_type",
        "image_sha256",
        "label_sha256",
    }
    try:
        with manifest_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or ()):
                raise DetectionOptimizationError(
                    "processed split_manifest.csv has missing required fields"
                )
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DetectionOptimizationError(
            f"cannot read processed split_manifest.csv: {manifest_path}"
        ) from exc

    rows_by_image: dict[Path, dict[str, str]] = {}
    for row in rows:
        split = row.get("split", "")
        if split not in _SPLITS:
            raise DetectionOptimizationError(
                f"processed manifest has invalid split: {split!r}"
            )
        image = _manifest_path(dataset_root, row.get("image_path"), "image_path", split)
        label = _manifest_path(dataset_root, row.get("label_path"), "label_path", split)
        if image in rows_by_image:
            raise DetectionOptimizationError(f"processed manifest has duplicate image: {image}")
        if image.stem != label.stem:
            raise DetectionOptimizationError(f"processed manifest image-label stem mismatch: {image}")
        rows_by_image[image] = row

    json_path = metadata[1]
    try:
        json_manifest = json.loads(
            json_path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_json_constant,
            parse_float=Decimal,
        )
    except DetectionOptimizationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise DetectionOptimizationError(
            f"cannot read processed split_manifest.json as strict JSON: {json_path}: {exc}"
        ) from exc
    if not isinstance(json_manifest, dict):
        raise DetectionOptimizationError(
            "processed split_manifest.json root must be an object"
        )
    _validate_json_value(json_manifest, "processed split_manifest.json")
    if "classes" in json_manifest and json_manifest.get("classes") != list(
        _frozen_class_names()
    ):
        raise DetectionOptimizationError(
            "processed split_manifest.json classes disagree with the frozen class order"
        )
    json_counts = json_manifest.get("counts")
    if (
        not isinstance(json_counts, dict)
        or set(json_counts) != set(_SPLITS)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in json_counts.values()
        )
    ):
        raise DetectionOptimizationError(
            "processed split_manifest.json counts must contain non-negative "
            "train, val, and test integers"
        )
    expected_counts = {
        split: sum(row.get("split") == split for row in rows) for split in _SPLITS
    }
    if json_counts != expected_counts:
        raise DetectionOptimizationError(
            "processed split_manifest.json counts disagree with split_manifest.csv"
        )
    json_splits = json_manifest.get("splits")
    if not isinstance(json_splits, dict) or set(json_splits) != set(_SPLITS):
        raise DetectionOptimizationError(
            "processed split_manifest.json must contain exactly train, val, and test splits"
        )

    json_rows_by_image: dict[Path, dict[str, object]] = {}
    for split in _SPLITS:
        entries = json_splits[split]
        if not isinstance(entries, list):
            raise DetectionOptimizationError(
                f"processed split_manifest.json split {split} must be an array"
            )
        if len(entries) != json_counts[split]:
            raise DetectionOptimizationError(
                f"processed split_manifest.json count disagrees for {split}"
            )
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise DetectionOptimizationError(
                    f"processed split_manifest.json entry {index} in {split} must be an object"
                )
            image = _manifest_path(
                dataset_root, entry.get("image_path"), "image_path", split
            )
            label = _manifest_path(
                dataset_root, entry.get("label_path"), "label_path", split
            )
            if image in json_rows_by_image:
                raise DetectionOptimizationError(
                    f"processed split_manifest.json has duplicate image: {image}"
                )
            if image.stem != label.stem:
                raise DetectionOptimizationError(
                    f"processed split_manifest.json image-label stem mismatch: {image}"
                )
            if entry.get("stem") != image.stem or entry.get("split") != split:
                raise DetectionOptimizationError(
                    f"processed split_manifest.json stem/split disagrees: {image.name}"
                )
            if "filename" in entry and entry.get("filename") != image.name:
                raise DetectionOptimizationError(
                    f"processed split_manifest.json filename disagrees: {image.name}"
                )
            csv_row = rows_by_image.get(image)
            if csv_row is None:
                raise DetectionOptimizationError(
                    f"processed split_manifest.json membership disagrees: {image.name}"
                )
            if _manifest_path(
                dataset_root, csv_row.get("label_path"), "label_path", split
            ) != label:
                raise DetectionOptimizationError(
                    f"processed split_manifest.json label path disagrees: {image.name}"
                )
            for field in ("image_sha256", "label_sha256"):
                if entry.get(field) != csv_row.get(field):
                    raise DetectionOptimizationError(
                        f"processed split_manifest.json {field} disagrees: {image.name}"
                    )
            if "sensor" in entry:
                sensor = entry.get("sensor")
                if (
                    not isinstance(sensor, str)
                    or sensor.upper() != csv_row.get("sensor_type")
                ):
                    raise DetectionOptimizationError(
                        "processed split_manifest.json has wrong sensor or disagrees "
                        f"with split_manifest.csv: {image.name}"
                    )
            if "group" in entry and "group" in csv_row:
                if str(entry.get("group")) != csv_row.get("group"):
                    raise DetectionOptimizationError(
                        f"processed split_manifest.json group disagrees: {image.name}"
                    )
            if "scene" in entry and "scene_label" in csv_row:
                if entry.get("scene") != csv_row.get("scene_label"):
                    raise DetectionOptimizationError(
                        f"processed split_manifest.json scene disagrees: {image.name}"
                    )
            json_rows_by_image[image] = entry
    if set(json_rows_by_image) != set(rows_by_image):
        raise DetectionOptimizationError(
            "processed split_manifest.json membership disagrees with split_manifest.csv"
        )

    selected_images: set[Path] = set()
    raw_root = _resolved_strict_child(
        REPOSITORY_ROOT / "artifacts/yolo_dataset",
        REPOSITORY_ROOT / "artifacts",
        "raw source dataset root",
    )
    for split, pairs in selected.items():
        raw_image_parent = _canonical_split_directory(raw_root, "images", split)
        raw_label_parent = _canonical_split_directory(raw_root, "labels", split)
        for image, label in pairs:
            selected_images.add(image)
            row = rows_by_image.get(image)
            if row is None or row.get("filename") != image.name:
                raise DetectionOptimizationError(
                    f"processed manifest membership mismatch: {image}"
                )
            if row.get("split") != split:
                raise DetectionOptimizationError(
                    f"processed manifest split mismatch: {image}"
                )
            if row.get("sensor_type") != sensor_type:
                raise DetectionOptimizationError(
                    f"processed manifest wrong sensor for {image}"
                )
            manifest_label = _manifest_path(
                dataset_root, row.get("label_path"), "label_path", split
            )
            if manifest_label != label:
                raise DetectionOptimizationError(
                    f"processed manifest label membership mismatch: {image}"
                )
            frozen = frozen_records.get(image.name)
            if frozen is None or frozen.sensor_type != sensor_type:
                raise DetectionOptimizationError(
                    f"processed manifest source membership mismatch: {image.name}"
                )
            if frozen.split != split:
                raise DetectionOptimizationError(
                    f"processed manifest source split mismatch: {image.name}"
                )
            source_image = (raw_image_parent / image.name).resolve()
            source_label = (raw_label_parent / label.name).resolve()
            if not source_image.is_relative_to(raw_image_parent):
                raise DetectionOptimizationError(
                    f"raw source image has a symlink escape: {source_image}"
                )
            if not source_label.is_relative_to(raw_label_parent):
                raise DetectionOptimizationError(
                    f"raw source label has a symlink escape: {source_label}"
                )
            if not source_image.is_file():
                raise DetectionOptimizationError(
                    f"raw source image does not exist: {source_image}"
                )
            if not source_label.is_file():
                raise DetectionOptimizationError(
                    f"raw source label does not exist: {source_label}"
                )
            if _sha256(source_image, "raw source image") != frozen.image_sha256:
                raise DetectionOptimizationError(
                    f"raw source image SHA256 mismatch: {source_image}"
                )
            if _sha256(source_label, "raw source label") != frozen.label_sha256:
                raise DetectionOptimizationError(
                    f"raw source label SHA256 mismatch: {source_label}"
                )
            if row.get("image_sha256") != frozen.image_sha256:
                raise DetectionOptimizationError(
                    f"processed manifest image source SHA256 mismatch: {image}"
                )
            if row.get("label_sha256") != frozen.label_sha256:
                raise DetectionOptimizationError(
                    f"processed manifest label source SHA256 mismatch: {label}"
                )
            if _sha256(label, "processed label") != frozen.label_sha256:
                raise DetectionOptimizationError(f"processed label SHA256 mismatch: {label}")
            if split != "test":
                try:
                    with Image.open(image) as processed_image:
                        actual_size = processed_image.size
                        processed_image.load()
                except (OSError, ValueError) as exc:
                    raise DetectionOptimizationError(
                        f"cannot decode processed image: {image}"
                    ) from exc
                if actual_size != candidate.native_image_size:
                    raise DetectionOptimizationError(
                        f"processed image dimensions mismatch: expected "
                        f"{candidate.native_image_size}, got {actual_size}: {image}"
                    )

    sensor_manifest_images = {
        image
        for image, row in rows_by_image.items()
        if row.get("sensor_type") == sensor_type
    }
    if sensor_manifest_images != selected_images:
        raise DetectionOptimizationError(
            f"processed manifest membership does not match the {sensor_type} view"
        )
    evidence = _content_evidence(dataset_root, selected)
    evidence["augmentation_report_sha256"] = report_sha256
    evidence["split_manifest_json_sha256"] = _sha256(
        json_path, "processed split_manifest.json"
    )
    return evidence


def build_execution_plan(
    matrix: OptimizationMatrix,
    *,
    require_datasets: bool = True,
) -> dict[str, object]:
    """Build a deterministic validation-only plan after strict candidate preflight."""
    _validate_runtime_matrix(matrix)
    formal_outputs = _formal_outputs(matrix.formal_configs)
    planned_candidates: list[dict[str, object]] = []
    validated_datasets: dict[tuple[Path, str, str], dict[str, object]] = {}
    frozen_records: dict[str, _FrozenDatasetRecord] | None = None
    for definition in sorted(matrix.candidates, key=lambda item: item.candidate_id):
        candidate = build_candidate_config(matrix, definition.candidate_id)
        _validate_candidate_contract(candidate, definition, formal_outputs)
        dataset_evidence: dict[str, object] | None = None
        if require_datasets:
            dataset_key = (
                candidate.data_path.resolve(),
                candidate.sensor_type,
                candidate.process_version,
            )
            if dataset_key not in validated_datasets:
                selected, class_evidence = _validate_dataset_view(candidate)
                if frozen_records is None:
                    frozen_records = _load_frozen_dataset_manifest()
                if candidate.process_version == "raw":
                    evidence = _validate_raw_dataset_manifest(
                        candidate.data_path.parents[2].resolve(),
                        candidate.sensor_type,
                        selected,
                        frozen_records,
                    )
                else:
                    evidence = _validate_processed_manifest(
                        candidate.data_path.parents[2].resolve(),
                        candidate,
                        selected,
                        frozen_records,
                    )
                evidence.update(class_evidence)
                validated_datasets[dataset_key] = evidence
            dataset_evidence = dict(validated_datasets[dataset_key])
        planned_candidate: dict[str, object] = {
            "candidate_id": definition.candidate_id,
            "sensor_type": candidate.sensor_type,
            "detector_id": candidate.detector_id,
            "process_version": candidate.process_version,
            "data_yaml": _relative_repository_path(candidate.data_path, "data_yaml"),
            "epochs": candidate.epochs,
            "seed": candidate.seed,
            "base_model": candidate.base_model,
            "model_input_size": candidate.model_input_size,
            "run_project": _relative_repository_path(
                candidate.run_project, "run_project"
            ),
            "run_name": candidate.run_name,
            "output_root": _relative_repository_path(
                candidate.output_root, "output_root"
            ),
            "command": (
                "python -m tools.run_detection_optimization train --matrix "
                f"{_MATRIX_COMMAND_PATH} --candidate {definition.candidate_id}"
            ),
        }
        if dataset_evidence is not None:
            planned_candidate["dataset_evidence"] = dataset_evidence
        planned_candidates.append(planned_candidate)
    return {
        "matrix_sha256": _sha256(matrix.source_path, "optimization matrix"),
        "seed": matrix.seed,
        "selection_split": matrix.selection_split,
        "minimum_map50_gain": matrix.minimum_map50_gain,
        "test_access": False,
        "execution": {
            "device": matrix.device,
            "batch": matrix.batch,
            "workers": matrix.workers,
        },
        "candidates": planned_candidates,
    }


def _reject_json_constant(value: str) -> object:
    raise DetectionOptimizationError(f"JSON constant is not permitted: {value}")


def _strict_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if not isinstance(key, str) or not key:
            raise DetectionOptimizationError("JSON object keys must be non-empty strings")
        if key in result:
            raise DetectionOptimizationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _validate_json_value(value: object, name: str = "JSON") -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str) or not key:
                raise DetectionOptimizationError(
                    f"{name} object keys must be non-empty strings"
                )
            _validate_json_value(nested, f"{name}.{key}")
        return
    if isinstance(value, list):
        for index, nested in enumerate(value):
            _validate_json_value(nested, f"{name}[{index}]")
        return
    if isinstance(value, Decimal) and not value.is_finite():
        raise DetectionOptimizationError(f"{name} must contain only finite values")
    if isinstance(value, float) and not math.isfinite(value):
        raise DetectionOptimizationError(f"{name} must contain only finite values")


def _json_ready(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _json_ready(nested) for key, nested in value.items()}
    if isinstance(value, list):
        return [_json_ready(nested) for nested in value]
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise DetectionOptimizationError("JSON must contain only finite values")
        return float(value)
    return value


def _load_strict_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise DetectionOptimizationError(f"required metrics file does not exist: {path}")
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_json_constant,
            parse_float=Decimal,
        )
    except DetectionOptimizationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise DetectionOptimizationError(f"cannot read strict JSON metrics: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DetectionOptimizationError(f"metrics report must be a JSON object: {path}")
    _validate_json_value(raw, "metrics report")
    return raw


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    _validate_json_value(payload)
    ready = _json_ready(payload)
    try:
        serialized = json.dumps(
            ready,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ) + "\n"
    except (TypeError, ValueError) as exc:
        raise DetectionOptimizationError(f"report is not strict JSON: {exc}") from exc
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        raise DetectionOptimizationError(f"cannot atomically write metrics: {path}: {exc}") from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _require_equal(
    report: Mapping[str, object], key: str, expected: object, report_name: str
) -> None:
    if report.get(key) != expected:
        raise DetectionOptimizationError(
            f"{report_name} {key} does not match the expected configuration"
        )


def _require_mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise DetectionOptimizationError(f"{name} must be a JSON object")
    return value


def _validate_report(
    report: Mapping[str, object],
    config: DetectionExperimentConfig,
    *,
    report_name: str,
) -> dict[str, Decimal]:
    _validate_json_value(report, report_name)
    expected = {
        "model_id": config.model_id,
        "split": _SELECTION_SPLIT,
        "model_version": config.version,
        "detector_id": config.detector_id,
        "sensor_type": config.sensor_type,
        "dataset_version": config.dataset_version,
        "process_version": config.process_version,
        "native_image_size": list(config.native_image_size),
        "model_input_size": [config.model_input_size, config.model_input_size],
        "seed": config.seed,
    }
    for key, value in expected.items():
        _require_equal(report, key, value, report_name)

    if not config.weight_path.is_file():
        raise DetectionOptimizationError(
            f"required weight file does not exist: {config.weight_path}"
        )
    actual_weight_sha256 = _sha256(config.weight_path, f"{report_name} weight")
    _require_equal(report, "weight_sha256", actual_weight_sha256, report_name)

    provenance = _require_mapping(report.get("provenance"), f"{report_name} provenance")
    expected_provenance = {
        "config_sha256": _sha256(config.source_path, f"{report_name} config"),
        "base_split_manifest_sha256": _sha256(
            REPOSITORY_ROOT / "docs/base_split_manifest.csv",
            "frozen base split manifest",
        ),
    }
    for key, value in expected_provenance.items():
        _require_equal(provenance, key, value, f"{report_name} provenance")

    raw_metrics = _require_mapping(report.get("metrics"), f"{report_name} metrics")
    metrics: dict[str, Decimal] = {}
    for key in ("precision", "recall", "map50", "map50_95"):
        value = raw_metrics.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, Decimal))
            or (isinstance(value, Decimal) and not value.is_finite())
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise DetectionOptimizationError(
                f"{report_name} metrics.{key} must be a finite number"
            )
        metrics[key] = value if isinstance(value, Decimal) else Decimal(str(value))
    return metrics


def _validate_execution(value: object, name: str) -> dict[str, object]:
    execution = _require_mapping(value, name)
    device = execution.get("device")
    batch = execution.get("batch")
    workers = execution.get("workers")
    if not isinstance(device, str) or not device.strip():
        raise DetectionOptimizationError(f"{name}.device must be a non-empty string")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
        raise DetectionOptimizationError(f"{name}.batch must be a positive integer")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise DetectionOptimizationError(
            f"{name}.workers must be a non-negative integer"
        )
    return {"device": device, "batch": batch, "workers": workers}


def _planned_candidate(
    plan: Mapping[str, object], candidate_id: str
) -> dict[str, object]:
    candidates = plan.get("candidates")
    if not isinstance(candidates, list):
        raise DetectionOptimizationError("execution plan candidates must be a list")
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("candidate_id") == candidate_id:
            return candidate
    raise DetectionOptimizationError(f"candidate missing from execution plan: {candidate_id}")


def _validate_optimization_block(
    report: Mapping[str, object],
    *,
    candidate_id: str,
    plan: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object], list[str]]:
    optimization = _require_mapping(
        report.get("optimization"), "candidate optimization block"
    )
    expected = {
        "candidate_id": candidate_id,
        "matrix_sha256": plan.get("matrix_sha256"),
        "selection_split": _SELECTION_SPLIT,
    }
    for key, value in expected.items():
        _require_equal(optimization, key, value, "candidate optimization block")
    for key, value in (
        ("test_used", False),
        ("test_integrity_checked", True),
    ):
        if type(optimization.get(key)) is not bool or optimization.get(key) is not value:
            raise DetectionOptimizationError(
                f"candidate optimization block {key} must be exactly {value}"
            )
    execution = _validate_execution(
        optimization.get("effective_execution"),
        "candidate optimization block effective_execution",
    )
    planned = _planned_candidate(plan, candidate_id)
    expected_evidence = _require_mapping(
        planned.get("dataset_evidence"), "planned candidate dataset_evidence"
    )
    evidence = _require_mapping(
        optimization.get("dataset_evidence"),
        "candidate optimization block dataset_evidence",
    )
    if set(evidence) != set(expected_evidence):
        raise DetectionOptimizationError(
            "candidate optimization block dataset_evidence does not match the expected configuration"
        )

    approved = _APPROVED_LEGACY_PROCESSED_METADATA_HASHES.get(candidate_id, {})
    metadata_drift: list[str] = []
    for key, expected_value in expected_evidence.items():
        actual_value = evidence.get(key)
        if actual_value == expected_value:
            continue
        if (
            planned.get("process_version") != "raw"
            and isinstance(actual_value, str)
            and actual_value in approved.get(key, set())
        ):
            metadata_drift.append(key)
            continue
        raise DetectionOptimizationError(
            "candidate optimization block dataset_evidence does not match the expected configuration"
        )
    return execution, evidence, metadata_drift


def _lstat_if_exists(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _is_link_or_reparse(metadata: os.stat_result) -> bool:
    if stat.S_ISLNK(metadata.st_mode):
        return True
    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _require_safe_path(
    path: Path,
    approved_parent: Path,
    name: str,
) -> os.stat_result | None:
    repository = REPOSITORY_ROOT.absolute()
    if not path.is_absolute() or not approved_parent.is_absolute():
        raise DetectionOptimizationError(f"{name} must be absolute")
    try:
        relative_parent = approved_parent.relative_to(repository)
        relative_path = path.relative_to(approved_parent)
    except ValueError as exc:
        raise DetectionOptimizationError(
            f"{name} must remain under its approved parent: {approved_parent}"
        ) from exc
    if not relative_path.parts or ".." in relative_path.parts:
        raise DetectionOptimizationError(
            f"{name} must remain strictly under its approved parent: {approved_parent}"
        )

    current = repository
    for part in (*relative_parent.parts, *relative_path.parts):
        current = current / part
        metadata = _lstat_if_exists(current)
        if metadata is not None and _is_link_or_reparse(metadata):
            raise DetectionOptimizationError(
                f"{name} must not contain a link or reparse point: {current}"
            )
    if not path.resolve().is_relative_to(approved_parent.resolve()):
        raise DetectionOptimizationError(
            f"{name} escapes its approved parent: {approved_parent}"
        )
    return _lstat_if_exists(path)


def _require_absent_execution_root(
    path: Path,
    approved_parent: Path,
    name: str,
) -> bool:
    if path.parent != approved_parent:
        raise DetectionOptimizationError(
            f"{name} must be an exact child of {approved_parent}"
        )
    existed = _require_safe_path(path, approved_parent, name) is not None
    if existed:
        existing_name = (
            "artifact path" if name == "candidate output_root" else "run directory"
        )
        raise DetectionOptimizationError(
            f"refusing existing {existing_name}: {path}"
        )
    return existed


def _require_exact_regular_artifact(
    result_path: object,
    expected_path: Path,
    approved_parent: Path,
    name: str,
    formal_outputs: Mapping[str, Path],
) -> Path:
    try:
        path = Path(result_path)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DetectionOptimizationError(f"trainer {name} must be a path") from exc
    if any(
        _paths_overlap(path.resolve(), formal.resolve())
        for formal in formal_outputs.values()
    ):
        raise DetectionOptimizationError(f"trainer returned a formal {name}")
    if path != expected_path or str(path) != str(expected_path):
        raise DetectionOptimizationError(
            f"trainer {name} does not match the exact candidate path"
        )
    metadata = _require_safe_path(path, approved_parent, f"trainer {name}")
    if metadata is None:
        raise DetectionOptimizationError(f"trainer {name} does not exist: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise DetectionOptimizationError(
            f"trainer {name} must be a regular file: {path}"
        )
    return path


def _safe_tree_files(
    root: Path,
    approved_parent: Path,
    name: str,
) -> set[Path]:
    metadata = _require_safe_path(root, approved_parent, name)
    if metadata is None:
        return set()
    if not stat.S_ISDIR(metadata.st_mode):
        raise DetectionOptimizationError(f"{name} must be a directory: {root}")
    files: set[Path] = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            children = list(directory.iterdir())
        except OSError as exc:
            raise DetectionOptimizationError(
                f"cannot inspect {name}: {directory}: {exc}"
            ) from exc
        for child in children:
            child_metadata = child.lstat()
            if _is_link_or_reparse(child_metadata):
                raise DetectionOptimizationError(
                    f"{name} contains a link or reparse point: {child}"
                )
            if stat.S_ISDIR(child_metadata.st_mode):
                pending.append(child)
            elif stat.S_ISREG(child_metadata.st_mode):
                files.add(child)
            else:
                raise DetectionOptimizationError(
                    f"{name} contains a non-regular artifact: {child}"
                )
    return files


def _cleanup_created_tree(
    root: Path,
    approved_parent: Path,
    name: str,
) -> None:
    if _lstat_if_exists(root) is None:
        return
    _safe_tree_files(root, approved_parent, name)
    shutil.rmtree(root)


def _candidate_lock_path(candidate_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", candidate_id):
        raise DetectionOptimizationError("candidate_id is not safe for lock ownership")
    return (
        REPOSITORY_ROOT / _OPTIMIZATION_LOCK_DIRECTORY / f"{candidate_id}.lock"
    ).absolute()


def _locked_error(candidate_id: str, lock_path: Path) -> DetectionOptimizationError:
    return DetectionOptimizationError(
        f"candidate training is locked for {candidate_id}: {lock_path}"
    )


def _validate_lock_directory(lock_directory: Path, candidate_id: str) -> None:
    repository = REPOSITORY_ROOT.absolute()
    prohibited_roots = (
        (repository / _CANDIDATE_OUTPUT_PARENT).absolute(),
        (repository / _FORMAL_RUN_PROJECT).absolute(),
        (repository / "models/versions").absolute(),
    )
    if any(_paths_overlap(lock_directory, root) for root in prohibited_roots):
        raise DetectionOptimizationError(
            f"candidate lock overlaps protected outputs: {candidate_id}"
        )
    try:
        metadata = _require_safe_path(
            lock_directory,
            repository,
            "optimization lock directory",
        )
        if metadata is None:
            lock_directory.mkdir(parents=True, exist_ok=True)
            metadata = _require_safe_path(
                lock_directory,
                repository,
                "optimization lock directory",
            )
    except (DetectionOptimizationError, OSError) as exc:
        raise _locked_error(candidate_id, lock_directory / f"{candidate_id}.lock") from exc
    if metadata is None or not stat.S_ISDIR(metadata.st_mode):
        raise _locked_error(candidate_id, lock_directory / f"{candidate_id}.lock")


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    return os.path.samestat(left, right)


def _add_cleanup_note(error: BaseException, message: str) -> None:
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(message)


def _lock_entry_metadata(path: Path, parent_descriptor: int | None) -> os.stat_result:
    if parent_descriptor is None:
        return path.lstat()
    return os.stat(path.name, dir_fd=parent_descriptor, follow_symlinks=False)


def _quarantine_candidate_lock(
    path: Path, parent_descriptor: int | None
) -> Path:
    quarantine = path.with_name(
        f".{path.name}.{secrets.token_hex(16)}.quarantine"
    )
    if parent_descriptor is None:
        os.rename(path, quarantine)
    else:
        os.rename(
            path.name,
            quarantine.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
        )
    return quarantine


def _restore_quarantined_lock(
    quarantine: Path,
    lock_path: Path,
    parent_descriptor: int | None,
) -> None:
    if parent_descriptor is None:
        os.rename(quarantine, lock_path)
        return
    os.link(
        quarantine.name,
        lock_path.name,
        src_dir_fd=parent_descriptor,
        dst_dir_fd=parent_descriptor,
        follow_symlinks=False,
    )
    os.unlink(quarantine.name, dir_fd=parent_descriptor)


def _windows_handle_identity(handle: int) -> tuple[int, int]:
    import ctypes
    from ctypes import wintypes

    class ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("file_attributes", wintypes.DWORD),
            ("creation_time", wintypes.FILETIME),
            ("last_access_time", wintypes.FILETIME),
            ("last_write_time", wintypes.FILETIME),
            ("volume_serial_number", wintypes.DWORD),
            ("file_size_high", wintypes.DWORD),
            ("file_size_low", wintypes.DWORD),
            ("number_of_links", wintypes.DWORD),
            ("file_index_high", wintypes.DWORD),
            ("file_index_low", wintypes.DWORD),
        ]

    information = ByHandleFileInformation()
    get_information = ctypes.WinDLL(
        "kernel32", use_last_error=True
    ).GetFileInformationByHandle
    get_information.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(ByHandleFileInformation),
    )
    get_information.restype = wintypes.BOOL
    if not get_information(handle, ctypes.byref(information)):
        raise ctypes.WinError(ctypes.get_last_error())
    file_index = information.file_index_high << 32 | information.file_index_low
    return information.volume_serial_number, file_index


def _delete_windows_quarantined_lock(
    quarantine: Path, expected: os.stat_result
) -> None:
    import ctypes
    from ctypes import wintypes

    class FileDispositionInformation(ctypes.Structure):
        _fields_ = [("delete_file", ctypes.c_ubyte)]

    create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    handle = create_file(
        str(quarantine),
        0x00010000 | 0x00000080,
        0x00000001 | 0x00000002 | 0x00000004,
        None,
        3,
        0x00200000,
        None,
    )
    invalid = ctypes.c_void_p(-1).value
    if handle == invalid:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        if _windows_handle_identity(int(handle)) != (
            expected.st_dev,
            expected.st_ino,
        ):
            raise DetectionOptimizationError(
                f"candidate lock quarantine handle identity changed: {quarantine}"
            )
        information = FileDispositionInformation(1)
        set_information = ctypes.WinDLL(
            "kernel32", use_last_error=True
        ).SetFileInformationByHandle
        set_information.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        set_information.restype = wintypes.BOOL
        if not set_information(
            handle,
            4,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        active = sys.exc_info()[1]
        close_handle = ctypes.WinDLL(
            "kernel32", use_last_error=True
        ).CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL
        if not close_handle(handle):
            close_error = ctypes.WinError(ctypes.get_last_error())
            if active is not None:
                _add_cleanup_note(
                    active,
                    f"candidate quarantine handle close failed: {close_error}",
                )
            else:
                raise close_error


def _close_candidate_lock_descriptors(
    descriptor: int,
    parent_descriptor: int | None,
) -> None:
    failures: list[OSError] = []
    for current in (descriptor, parent_descriptor):
        if current is None:
            continue
        try:
            os.close(current)
        except OSError as exc:
            failures.append(exc)
    if failures:
        raise failures[0]


def _remove_owned_candidate_lock(
    candidate_id: str,
    lock_path: Path,
    descriptor: int,
    expected_metadata: os.stat_result | None,
    parent_descriptor: int | None,
) -> None:
    quarantine: Path | None = None
    removed_owned_entry = False
    try:
        held = os.stat(descriptor)
        if expected_metadata is not None and not _same_file(held, expected_metadata):
            raise DetectionOptimizationError(
                f"candidate lock descriptor ownership changed: {lock_path}"
            )

        quarantine = _quarantine_candidate_lock(lock_path, parent_descriptor)
        moved = _lock_entry_metadata(quarantine, parent_descriptor)
        if (
            _is_link_or_reparse(moved)
            or not stat.S_ISREG(moved.st_mode)
            or not _same_file(moved, held)
        ):
            try:
                _restore_quarantined_lock(
                    quarantine, lock_path, parent_descriptor
                )
            except OSError as restore_error:
                raise DetectionOptimizationError(
                    "candidate lock quarantine ownership mismatch; replacement "
                    f"preserved at {quarantine}; restore failed: {restore_error}"
                ) from restore_error
            raise DetectionOptimizationError(
                "candidate lock quarantine ownership mismatch; replacement "
                f"restored to {lock_path}"
            )

        if os.name == "nt":
            _delete_windows_quarantined_lock(quarantine, held)
        else:
            if parent_descriptor is None:
                quarantine.unlink()
            else:
                os.unlink(quarantine.name, dir_fd=parent_descriptor)
        removed_owned_entry = True
    finally:
        active = sys.exc_info()[1]
        try:
            _close_candidate_lock_descriptors(descriptor, parent_descriptor)
        except OSError as close_error:
            if active is not None:
                _add_cleanup_note(
                    active, f"candidate lock descriptor close failed: {close_error}"
                )
            else:
                raise DetectionOptimizationError(
                    f"cannot close candidate lock for {candidate_id}: {close_error}"
                ) from close_error

    if removed_owned_entry:
        public_entry = _lstat_if_exists(lock_path)
        private_entry = (
            _lstat_if_exists(quarantine) if quarantine is not None else None
        )
        if public_entry is not None:
            raise DetectionOptimizationError(
                "candidate lock replacement appeared during ownership-bound release: "
                f"{lock_path}"
            )
        if private_entry is not None:
            raise DetectionOptimizationError(
                "candidate lock quarantine was substituted during release and was "
                f"preserved: {quarantine}"
            )


def _release_candidate_lock(lock: _CandidateLock) -> None:
    try:
        _remove_owned_candidate_lock(
            lock.candidate_id,
            lock.path,
            lock.descriptor,
            lock.metadata,
            lock.parent_descriptor,
        )
    except (OSError, DetectionOptimizationError) as exc:
        raise DetectionOptimizationError(
            f"cannot release candidate lock for {lock.candidate_id}: {exc}"
        ) from exc


def _open_windows_candidate_lock(path: Path) -> int:
    import ctypes
    from ctypes import wintypes
    import msvcrt

    create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    handle = create_file(
        str(path),
        0x40000000 | 0x00000080,
        0x00000001 | 0x00000002 | 0x00000004,
        None,
        1,
        0x00000080 | 0x00200000,
        None,
    )
    invalid = ctypes.c_void_p(-1).value
    if handle == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    converted = False
    try:
        descriptor = msvcrt.open_osfhandle(
            int(handle), os.O_WRONLY | getattr(os, "O_BINARY", 0)
        )
        converted = True
        return descriptor
    finally:
        if not converted:
            active = sys.exc_info()[1]
            close_handle = ctypes.WinDLL(
                "kernel32", use_last_error=True
            ).CloseHandle
            close_handle.argtypes = (wintypes.HANDLE,)
            close_handle.restype = wintypes.BOOL
            if not close_handle(handle):
                close_error = ctypes.WinError(ctypes.get_last_error())
                if active is not None:
                    _add_cleanup_note(
                        active,
                        f"candidate lock handle close failed: {close_error}",
                    )
                else:
                    raise close_error


def _open_candidate_lock_parent(lock_directory: Path) -> int | None:
    if os.name == "nt":
        return None
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    before = lock_directory.lstat()
    descriptor = os.open(lock_directory, flags)
    validated = False
    try:
        opened = os.fstat(descriptor)
        current = lock_directory.lstat()
        if (
            _is_link_or_reparse(current)
            or not stat.S_ISDIR(current.st_mode)
            or not _same_file(before, current)
            or not _same_file(current, opened)
        ):
            raise DetectionOptimizationError(
                f"candidate lock parent identity changed: {lock_directory}"
            )
        validated = True
        return descriptor
    finally:
        if not validated:
            active = sys.exc_info()[1]
            try:
                os.close(descriptor)
            except OSError as close_error:
                if active is not None:
                    _add_cleanup_note(
                        active, f"candidate lock parent close failed: {close_error}"
                    )
                else:
                    raise


def _acquire_candidate_lock(
    candidate_id: str,
    matrix_sha256: str,
) -> _CandidateLock:
    lock_path = _candidate_lock_path(candidate_id)
    lock_directory = lock_path.parent
    _validate_lock_directory(lock_directory, candidate_id)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    parent_descriptor: int | None = None
    descriptor: int | None = None
    try:
        parent_descriptor = _open_candidate_lock_parent(lock_directory)
        try:
            if parent_descriptor is None:
                descriptor = _open_windows_candidate_lock(lock_path)
            else:
                descriptor = os.open(
                    lock_path.name,
                    flags,
                    0o600,
                    dir_fd=parent_descriptor,
                )
        finally:
            if descriptor is None and parent_descriptor is not None:
                active = sys.exc_info()[1]
                try:
                    os.close(parent_descriptor)
                except Exception as close_error:
                    if active is not None:
                        _add_cleanup_note(
                            active, f"lock parent close failed: {close_error}"
                        )
                    else:
                        raise
                finally:
                    parent_descriptor = None
    except OSError as exc:
        raise _locked_error(candidate_id, lock_path) from exc

    if descriptor is None:
        raise RuntimeError("candidate lock creation returned no descriptor")

    lock: _CandidateLock | None = None
    initialized = False
    try:
        metadata = os.fstat(descriptor)
        lock = _CandidateLock(
            candidate_id,
            lock_path,
            descriptor,
            metadata,
            parent_descriptor,
        )
        ownership = {
            "pid": os.getpid(),
            "candidate_id": candidate_id,
            "matrix_sha256": matrix_sha256,
        }
        payload = (
            json.dumps(
                ownership,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("short write while recording lock ownership")
            offset += written
        os.fsync(descriptor)
        initialized = True
        return lock
    finally:
        active = sys.exc_info()[1]
        if not initialized:
            try:
                _remove_owned_candidate_lock(
                    candidate_id,
                    lock_path,
                    descriptor,
                    lock.metadata if lock is not None else None,
                    parent_descriptor,
                )
            except (OSError, DetectionOptimizationError) as cleanup_error:
                if active is not None:
                    _add_cleanup_note(
                        active,
                        "candidate lock initialization cleanup failed: "
                        f"{cleanup_error}",
                    )
                else:
                    raise


def _train_candidate_locked(
    matrix: OptimizationMatrix,
    candidate_id: str,
    effective_execution: Mapping[str, object],
    trainer: Callable[..., TrainResult],
) -> TrainResult:
    plan = build_execution_plan(matrix, require_datasets=True)
    config = build_candidate_config(matrix, candidate_id)
    config = replace(config, **effective_execution)

    formal_outputs = _formal_outputs(matrix.formal_configs)
    output_parent = (REPOSITORY_ROOT / _CANDIDATE_OUTPUT_PARENT).absolute()
    run_directory = config.run_project / config.run_name
    output_existed = _require_absent_execution_root(
        config.output_root,
        output_parent,
        "candidate output_root",
    )
    run_existed = _require_absent_execution_root(
        run_directory,
        config.run_project,
        "candidate run directory",
    )

    dispatched = False
    completed = False
    try:
        dispatched = True
        result = trainer(config, overwrite=False)
        _require_exact_regular_artifact(
            result.weight_path,
            config.weight_path,
            output_parent,
            "weight_path",
            formal_outputs,
        )
        _require_exact_regular_artifact(
            result.metrics_path,
            config.metrics_path,
            output_parent,
            "metrics_path",
            formal_outputs,
        )

        produced_files = _safe_tree_files(
            config.output_root,
            output_parent,
            "candidate output_root",
        )
        expected_files = {config.weight_path, config.metrics_path}
        if produced_files != expected_files:
            raise DetectionOptimizationError(
                "trainer produced unexpected candidate artifacts"
            )

        report = _load_strict_json(config.metrics_path)
        _validate_json_value(result.report, "trainer report")
        normalized_result_report = json.loads(
            json.dumps(result.report, ensure_ascii=False, allow_nan=False),
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_json_constant,
            parse_float=Decimal,
        )
        if normalized_result_report != report:
            raise DetectionOptimizationError(
                "trainer report does not match the metrics file"
            )
        _validate_report(report, config, report_name="candidate report")
        planned = _planned_candidate(plan, candidate_id)
        augmented = dict(report)
        augmented["optimization"] = {
            "candidate_id": candidate_id,
            "matrix_sha256": plan["matrix_sha256"],
            "selection_split": _SELECTION_SPLIT,
            "test_used": False,
            "test_integrity_checked": True,
            "effective_execution": effective_execution,
            "dataset_evidence": planned["dataset_evidence"],
        }
        _atomic_write_json(config.metrics_path, augmented)
        written = _load_strict_json(config.metrics_path)
        training_result = TrainResult(
            config.weight_path,
            config.metrics_path,
            _json_ready(written),  # type: ignore[arg-type]
        )
        completed = True
        return training_result
    finally:
        active = sys.exc_info()[1]
        cleanup_failures: list[str] = []
        if dispatched and not completed:
            for root, parent, name, existed in (
                (
                    config.output_root,
                    output_parent,
                    "candidate output_root",
                    output_existed,
                ),
                (
                    run_directory,
                    config.run_project,
                    "candidate run directory",
                    run_existed,
                ),
            ):
                if existed:
                    continue
                try:
                    _cleanup_created_tree(root, parent, name)
                except (OSError, DetectionOptimizationError) as cleanup_error:
                    cleanup_failures.append(f"{name}: {cleanup_error}")
        if cleanup_failures:
            message = "candidate cleanup failed: " + "; ".join(cleanup_failures)
            if active is not None:
                _add_cleanup_note(active, message)
            else:
                raise DetectionOptimizationError(message)


def train_candidate(
    matrix: OptimizationMatrix,
    candidate_id: str,
    *,
    device: str | None = None,
    batch: int | None = None,
    workers: int | None = None,
    trainer: Callable[..., TrainResult] = train_detector,
) -> TrainResult:
    """Train one named candidate after full preflight and bind its execution evidence."""
    definition = next(
        (item for item in matrix.candidates if item.candidate_id == candidate_id),
        None,
    )
    if definition is None:
        raise DetectionOptimizationError(f"unknown candidate_id: {candidate_id}")

    lock = _acquire_candidate_lock(
        candidate_id,
        _sha256(matrix.source_path, "optimization matrix"),
    )
    try:
        effective_execution = _validate_execution(
            {
                "device": matrix.device if device is None else device,
                "batch": matrix.batch if batch is None else batch,
                "workers": matrix.workers if workers is None else workers,
            },
            "execution override",
        )
        return _train_candidate_locked(
            matrix,
            candidate_id,
            effective_execution,
            trainer,
        )
    finally:
        active = sys.exc_info()[1]
        try:
            _release_candidate_lock(lock)
        except (OSError, DetectionOptimizationError) as release_error:
            if active is not None:
                _add_cleanup_note(
                    active, f"candidate lock release failed: {release_error}"
                )
            else:
                raise DetectionOptimizationError(
                    f"candidate lock release failed for {candidate_id}: {release_error}"
                ) from release_error


def compare_candidates(matrix: OptimizationMatrix) -> dict[str, object]:
    """Validate and rank all candidate reports using validation metrics only."""
    plan = build_execution_plan(matrix, require_datasets=True)
    baselines: dict[str, Decimal] = {}
    for sensor in ("IR", "SAR"):
        try:
            config = load_experiment_config(matrix.formal_configs[sensor])
        except (KeyError, DetectionExperimentError) as exc:
            raise DetectionOptimizationError(
                f"cannot load formal baseline for {sensor}: {exc}"
            ) from exc
        report = _load_strict_json(config.metrics_path)
        metrics = _validate_report(report, config, report_name=f"formal {sensor} report")
        baselines[sensor] = metrics["map50"]

    rankings: dict[str, list[dict[str, object]]] = {"IR": [], "SAR": []}
    for definition in matrix.candidates:
        config = build_candidate_config(matrix, definition.candidate_id)
        report = _load_strict_json(config.metrics_path)
        metrics = _validate_report(
            report,
            config,
            report_name=f"candidate {definition.candidate_id} report",
        )
        execution, evidence, metadata_drift = _validate_optimization_block(
            report,
            candidate_id=definition.candidate_id,
            plan=plan,
        )
        baseline_map50 = baselines[definition.sensor_type]
        exact_gain = metrics["map50"] - baseline_map50
        eligible = exact_gain >= Decimal(str(matrix.minimum_map50_gain))
        ranking = {
                "candidate_id": definition.candidate_id,
                "sensor_type": definition.sensor_type,
                "process_version": definition.process_version,
                "metrics": metrics,
                "baseline_map50": baseline_map50,
                "map50_gain": exact_gain,
                "eligible_for_promotion_review": eligible,
                "eligibility_reason": (
                    "minimum_val_map50_gain_met"
                    if eligible
                    else "minimum_val_map50_gain_not_met"
                ),
                "weight_sha256": _sha256(
                    config.weight_path, f"candidate {definition.candidate_id} weight"
                ),
                "config_sha256": _sha256(
                    config.source_path, f"candidate {definition.candidate_id} config"
                ),
                "execution": execution,
                "dataset_evidence": evidence,
        }
        if metadata_drift:
            ranking["metadata_hash_compatibility"] = {
                "status": "approved_legacy_metadata_hashes",
                "drifted_keys": metadata_drift,
            }
        rankings[definition.sensor_type].append(ranking)

    for sensor in rankings:
        rankings[sensor].sort(
            key=lambda item: (
                -item["metrics"]["map50"],
                -item["metrics"]["map50_95"],
                -item["metrics"]["precision"],
                -item["metrics"]["recall"],
                item["candidate_id"],
            )
        )
        for item in rankings[sensor]:
            item["metrics"] = _json_ready(item["metrics"])
            item["baseline_map50"] = _json_ready(item["baseline_map50"])
            item["map50_gain"] = _json_ready(item["map50_gain"])

    result: dict[str, object] = {
        "status": "candidate_comparison_complete",
        "matrix_sha256": plan["matrix_sha256"],
        "selection_split": _SELECTION_SPLIT,
        "test_used": False,
        "test_integrity_checked": True,
        "registry_mutated": False,
        "pipeline_mutated": False,
        "rankings": rankings,
    }
    _validate_json_value(result, "comparison report")
    json.dumps(result, allow_nan=False)
    return result
