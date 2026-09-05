"""Frozen configuration boundary for the anonymous IR/SAR sensor classifier."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

from scene_understanding.experiment import (
    REPOSITORY_ROOT,
    SceneExperimentError,
    _sha256,
    load_scene_config,
    scene_provenance,
    validate_scene_manifest,
)


_SENSOR_MODEL_ID = "sensor_v1"
_SENSOR_VERSION = "1.0.0"
_SENSOR_CLASSES = ("IR", "SAR")
_SENSOR_SPLITS = {"train": 540, "val": 104, "test": 106}
_SENSOR_INPUT_SIZE = (224, 224)
_SENSOR_NATIVE_SIZE = (640, 512)
_SENSOR_MANIFEST = REPOSITORY_ROOT / "docs" / "scene_manifest.csv"
_SENSOR_OUTPUT_ROOT = REPOSITORY_ROOT / "artifacts" / "models" / "sensor" / _SENSOR_MODEL_ID


class SensorExperimentError(SceneExperimentError):
    """Raised when a sensor_v1 artifact would drift from the frozen base split."""


@dataclass(frozen=True, slots=True)
class SensorExperimentConfig:
    source_path: Path
    model_id: str
    model_version: str
    seed: int
    input_size: tuple[int, int]
    native_image_size: tuple[int, int]
    epochs: int
    batch_size: int
    learning_rate: float
    device: str
    num_workers: int
    data_version: str
    classes: tuple[str, ...]
    expected_split_counts: Mapping[str, int]
    manifest_path: Path
    output_root: Path
    onnx_opset: int

    @property
    def weight_path(self) -> Path:
        return self.output_root / "model.pth"

    @property
    def onnx_path(self) -> Path:
        return self.output_root / f"{self.model_id}.onnx"

    @property
    def model_spec_path(self) -> Path:
        return self.output_root / "model_spec.yaml"

    @property
    def reference_input_path(self) -> Path:
        return self.output_root / "reference_input.npy"

    @property
    def reference_output_path(self) -> Path:
        return self.output_root / "reference_output.npy"

    @property
    def metrics_path(self) -> Path:
        return self.output_root / "metrics_test.json"


def _required_text(raw: Mapping[str, object], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value.strip():
        raise SensorExperimentError(f"{name} must be a non-empty string")
    return value.strip()


def _positive_int(raw: Mapping[str, object], name: str, *, zero_allowed: bool = False) -> int:
    value = raw.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (value == 0 and not zero_allowed):
        raise SensorExperimentError(f"{name} must be a positive integer")
    return value


def _pair(raw: Mapping[str, object], name: str) -> tuple[int, int]:
    value = raw.get(name)
    if not isinstance(value, list) or len(value) != 2 or any(
        isinstance(entry, bool) or not isinstance(entry, int) or entry <= 0 for entry in value
    ):
        raise SensorExperimentError(f"{name} must be a two-item positive integer list")
    return value[0], value[1]


def _repository_path(raw: Mapping[str, object], name: str) -> Path:
    path = Path(_required_text(raw, name))
    return (REPOSITORY_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_sensor_config(path: str | Path) -> SensorExperimentConfig:
    """Load a fixed binary classifier config; arbitrary data sources are rejected."""
    source_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SensorExperimentError(f"cannot read sensor config: {source_path}") from exc
    if not isinstance(raw, dict):
        raise SensorExperimentError("sensor config must be a mapping")
    classes = raw.get("classes")
    split_counts = raw.get("expected_split_counts")
    onnx = raw.get("onnx")
    if not isinstance(classes, list) or tuple(classes) != _SENSOR_CLASSES:
        raise SensorExperimentError(f"classes must be {list(_SENSOR_CLASSES)}")
    if split_counts != _SENSOR_SPLITS:
        raise SensorExperimentError("expected_split_counts must match base_split_v1")
    if not isinstance(onnx, dict):
        raise SensorExperimentError("onnx must be a mapping")
    model_id = _required_text(raw, "model_id")
    model_version = _required_text(raw, "model_version")
    if model_id != _SENSOR_MODEL_ID:
        raise SensorExperimentError(f"model_id must be {_SENSOR_MODEL_ID}")
    if model_version != _SENSOR_VERSION:
        raise SensorExperimentError(f"model_version must be {_SENSOR_VERSION}")
    if _required_text(raw, "model") != "resnet18":
        raise SensorExperimentError("model must be resnet18")
    if _positive_int(raw, "seed", zero_allowed=True) != 20260705:
        raise SensorExperimentError("seed must be 20260705")
    if _pair(raw, "input_size") != _SENSOR_INPUT_SIZE:
        raise SensorExperimentError(f"input_size must be {_SENSOR_INPUT_SIZE}")
    if _pair(raw, "native_image_size") != _SENSOR_NATIVE_SIZE:
        raise SensorExperimentError(f"native_image_size must be {_SENSOR_NATIVE_SIZE}")
    if _required_text(raw, "data_version") != "base_split_v1":
        raise SensorExperimentError("data_version must be base_split_v1")
    manifest_path = _repository_path(raw, "manifest_path")
    output_root = _repository_path(raw, "output_root")
    if manifest_path != _SENSOR_MANIFEST:
        raise SensorExperimentError("manifest_path must use canonical docs/scene_manifest.csv")
    if output_root != _SENSOR_OUTPUT_ROOT:
        raise SensorExperimentError("output_root must use canonical sensor_v1 artifact directory")
    if _positive_int(onnx, "opset") != 17:
        raise SensorExperimentError("onnx opset must be 17")
    learning_rate = raw.get("learning_rate")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
        raise SensorExperimentError("learning_rate must be positive")
    device = _required_text(raw, "device")
    if device != "cpu":
        raise SensorExperimentError("device must be cpu for frozen sensor evaluation")
    return SensorExperimentConfig(
        source_path=source_path,
        model_id=model_id,
        model_version=model_version,
        seed=20260705,
        input_size=_SENSOR_INPUT_SIZE,
        native_image_size=_SENSOR_NATIVE_SIZE,
        epochs=_positive_int(raw, "epochs"),
        batch_size=_positive_int(raw, "batch_size"),
        learning_rate=float(learning_rate),
        device=device,
        num_workers=_positive_int(raw, "num_workers", zero_allowed=True),
        data_version="base_split_v1",
        classes=_SENSOR_CLASSES,
        expected_split_counts=dict(_SENSOR_SPLITS),
        manifest_path=manifest_path,
        output_root=output_root,
        onnx_opset=17,
    )


def validate_sensor_manifest(config: SensorExperimentConfig) -> dict[str, int]:
    """Verify that only frozen R1 metadata supplies the binary training labels."""
    scene_config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")
    validate_scene_manifest(scene_config)
    try:
        with config.manifest_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise SensorExperimentError(f"cannot read sensor manifest: {config.manifest_path}") from exc
    counts = {split: 0 for split in config.expected_split_counts}
    for row in rows:
        sensor_type = row.get("sensor_type")
        split = row.get("split")
        if sensor_type not in config.classes:
            raise SensorExperimentError("sensor manifest contains an unknown sensor_type")
        if split not in counts:
            raise SensorExperimentError("sensor manifest contains an invalid split")
        counts[split] += 1
    if counts != dict(config.expected_split_counts):
        raise SensorExperimentError("sensor manifest split counts do not match base_split_v1")
    return counts


def sensor_provenance(config: SensorExperimentConfig) -> dict[str, object]:
    """Use the same environment and frozen-manifest evidence as the scene model."""
    scene_config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")
    base = scene_provenance(scene_config)
    return {
        "config_sha256": _sha256(config.source_path),
        "scene_manifest_sha256": base["scene_manifest_sha256"],
        "base_split_manifest_sha256": base["base_split_manifest_sha256"],
        "environment": base["environment"],
    }
