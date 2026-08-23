"""Frozen configuration boundary for the formal scene classifier."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib
from pathlib import Path
import sys
from typing import Mapping

import yaml
from PIL import Image

from data_pipeline.manifest_paths import resolve_manifest_path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_FORMAL_MODEL_ID = "scene_v1"
_FORMAL_VERSION = "1.0.0"
_FORMAL_SEED = 20260705
_FORMAL_INPUT_SIZE = (224, 224)
_FORMAL_NATIVE_IMAGE_SIZE = (640, 512)
_FORMAL_CLASSES = ("air", "sea", "urban", "forest")
_FORMAL_SPLIT_COUNTS = {"train": 540, "val": 104, "test": 106}
_FORMAL_MANIFEST = REPOSITORY_ROOT / "docs" / "scene_manifest.csv"
_FORMAL_OUTPUT_ROOT = REPOSITORY_ROOT / "artifacts" / "models" / "scene" / _FORMAL_MODEL_ID
_FROZEN_SPLIT_MANIFEST = REPOSITORY_ROOT / "docs" / "base_split_manifest.csv"


class SceneExperimentError(ValueError):
    """Raised when a formal scene experiment violates its frozen contract."""


@dataclass(frozen=True, slots=True)
class SceneExperimentConfig:
    source_path: Path
    model_id: str
    model_version: str
    model: str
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
    def metrics_path(self) -> Path:
        return self.output_root / "metrics_test.json"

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


def _required_text(raw: Mapping[str, object], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise SceneExperimentError(f"{field} must be a non-empty string")
    return value.strip()


def _positive_int(raw: Mapping[str, object], field: str, *, zero_allowed: bool = False) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SceneExperimentError(f"{field} must be an integer")
    if value < 0 or (value == 0 and not zero_allowed):
        raise SceneExperimentError(f"{field} must be positive")
    return value


def _pair(raw: Mapping[str, object], field: str) -> tuple[int, int]:
    value = raw.get(field)
    if not isinstance(value, list) or len(value) != 2:
        raise SceneExperimentError(f"{field} must be a two-item list")
    if any(isinstance(entry, bool) or not isinstance(entry, int) or entry <= 0 for entry in value):
        raise SceneExperimentError(f"{field} values must be positive integers")
    return value[0], value[1]


def _classes(raw: Mapping[str, object]) -> tuple[str, ...]:
    value = raw.get("classes")
    if not isinstance(value, list) or not value or not all(
        isinstance(entry, str) and entry.strip() for entry in value
    ):
        raise SceneExperimentError("classes must be a non-empty list of strings")
    return tuple(value)


def _split_counts(raw: Mapping[str, object]) -> dict[str, int]:
    value = raw.get("expected_split_counts")
    if not isinstance(value, dict) or set(value) != set(_FORMAL_SPLIT_COUNTS):
        raise SceneExperimentError("expected_split_counts must define train, val, and test")
    result: dict[str, int] = {}
    for split, count in value.items():
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise SceneExperimentError("expected_split_counts values must be positive integers")
        result[split] = count
    return result


def _repository_path(raw: Mapping[str, object], field: str) -> Path:
    value = Path(_required_text(raw, field))
    return (REPOSITORY_ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scene_provenance(config: SceneExperimentConfig) -> dict[str, object]:
    """Return JSON-safe provenance shared by every formal scene artifact."""
    try:
        torch = importlib.import_module("torch")
        torchvision = importlib.import_module("torchvision")
    except ImportError as exc:
        raise SceneExperimentError("formal scene provenance requires torch and torchvision") from exc
    environment = {
        "python": sys.version.split()[0],
        "torch": getattr(torch, "__version__", None),
        "torchvision": getattr(torchvision, "__version__", None),
    }
    if not all(value is not None and str(value) for value in environment.values()):
        raise SceneExperimentError("formal scene environment version is unavailable")
    return {
        "config_sha256": _sha256(config.source_path),
        "scene_manifest_sha256": _sha256(config.manifest_path),
        "base_split_manifest_sha256": _sha256(_FROZEN_SPLIT_MANIFEST),
        "environment": {key: str(value) for key, value in environment.items()},
    }


def _read_csv(path: Path, required_fields: set[str], *, description: str) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not required_fields.issubset(reader.fieldnames or ()):
                raise SceneExperimentError(f"{description} has missing required fields")
            return list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise SceneExperimentError(f"cannot read {description}: {path}") from exc


def load_scene_config(path: str | Path) -> SceneExperimentConfig:
    """Load and validate the immutable formal scene-model configuration."""
    source_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SceneExperimentError(f"cannot read scene config: {source_path}") from exc
    if not isinstance(raw, dict):
        raise SceneExperimentError("scene config must be a mapping")

    model_id = _required_text(raw, "model_id")
    model_version = _required_text(raw, "model_version")
    model = _required_text(raw, "model")
    seed = _positive_int(raw, "seed", zero_allowed=True)
    input_size = _pair(raw, "input_size")
    native_image_size = _pair(raw, "native_image_size")
    classes = _classes(raw)
    expected_split_counts = _split_counts(raw)
    manifest_path = _repository_path(raw, "manifest_path")
    output_root = _repository_path(raw, "output_root")
    onnx = raw.get("onnx")
    if not isinstance(onnx, dict):
        raise SceneExperimentError("onnx must be a mapping")
    onnx_opset = _positive_int(onnx, "opset")

    if model_id != _FORMAL_MODEL_ID:
        raise SceneExperimentError(f"model_id must be {_FORMAL_MODEL_ID}")
    if model_version != _FORMAL_VERSION:
        raise SceneExperimentError(f"model_version must be {_FORMAL_VERSION}")
    if model != "resnet18":
        raise SceneExperimentError("model must be resnet18")
    if seed != _FORMAL_SEED:
        raise SceneExperimentError(f"seed must be {_FORMAL_SEED}")
    if input_size != _FORMAL_INPUT_SIZE:
        raise SceneExperimentError(f"input_size must be {_FORMAL_INPUT_SIZE}")
    if native_image_size != _FORMAL_NATIVE_IMAGE_SIZE:
        raise SceneExperimentError(f"native_image_size must be {_FORMAL_NATIVE_IMAGE_SIZE}")
    if classes != _FORMAL_CLASSES:
        raise SceneExperimentError(f"classes must be {list(_FORMAL_CLASSES)}")
    if expected_split_counts != _FORMAL_SPLIT_COUNTS:
        raise SceneExperimentError("expected_split_counts must match base_split_v1")
    if _required_text(raw, "data_version") != "base_split_v1":
        raise SceneExperimentError("data_version must be base_split_v1")
    if manifest_path != _FORMAL_MANIFEST:
        raise SceneExperimentError("manifest_path must use canonical docs/scene_manifest.csv")
    if output_root != _FORMAL_OUTPUT_ROOT:
        raise SceneExperimentError("output_root must use the canonical scene_v1 artifact directory")
    if onnx_opset != 17:
        raise SceneExperimentError("onnx opset must be 17")

    return SceneExperimentConfig(
        source_path=source_path,
        model_id=model_id,
        model_version=model_version,
        model=model,
        seed=seed,
        input_size=input_size,
        native_image_size=native_image_size,
        epochs=_positive_int(raw, "epochs"),
        batch_size=_positive_int(raw, "batch_size"),
        learning_rate=float(raw.get("learning_rate", 0.0)),
        device=_required_text(raw, "device"),
        num_workers=_positive_int(raw, "num_workers", zero_allowed=True),
        data_version="base_split_v1",
        classes=classes,
        expected_split_counts=expected_split_counts,
        manifest_path=manifest_path,
        output_root=output_root,
        onnx_opset=onnx_opset,
    )


def validate_scene_manifest(config: SceneExperimentConfig) -> dict[str, int]:
    """Bind the scene manifest to the immutable split, image bytes, and labels."""
    frozen_rows = _read_csv(
        _FROZEN_SPLIT_MANIFEST,
        {"filename", "split", "sensor_type", "scene_label", "image_sha256"},
        description="frozen split manifest",
    )
    frozen_by_filename: dict[str, dict[str, str]] = {}
    for row in frozen_rows:
        filename = row.get("filename", "")
        if not filename or filename in frozen_by_filename:
            raise SceneExperimentError("frozen split manifest contains invalid duplicate filenames")
        frozen_by_filename[filename] = row

    rows = _read_csv(
        config.manifest_path,
        {"image_path", "split", "scene_label", "sensor_type", "process_version"},
        description="scene manifest",
    )
    if len(rows) != len(frozen_by_filename):
        raise SceneExperimentError("scene manifest row count does not match the frozen split")

    actual_counts = {split: 0 for split in config.expected_split_counts}
    seen_filenames: set[str] = set()
    for row in rows:
        image_path = resolve_manifest_path(row.get("image_path", ""), config.manifest_path)
        filename = image_path.name
        frozen = frozen_by_filename.get(filename)
        if frozen is None or filename in seen_filenames:
            raise SceneExperimentError("scene manifest contains an unknown or duplicate image")
        seen_filenames.add(filename)
        for field in ("split", "scene_label", "sensor_type"):
            if row.get(field) != frozen.get(field):
                raise SceneExperimentError(f"scene manifest {field} does not match frozen split")
        if row.get("process_version") != "raw":
            raise SceneExperimentError("scene manifest process_version must be raw")
        split = row.get("split")
        if split not in actual_counts:
            raise SceneExperimentError("scene manifest split is invalid")
        expected_image_path = (
            REPOSITORY_ROOT / "artifacts" / "yolo_dataset" / "images" / split / filename
        ).resolve()
        if image_path != expected_image_path:
            raise SceneExperimentError("scene manifest image_path is not canonical")
        if _sha256(image_path) != frozen["image_sha256"]:
            raise SceneExperimentError(f"scene manifest image hash mismatch: {image_path}")
        try:
            with Image.open(image_path) as image:
                image_size = image.size
        except (OSError, ValueError) as exc:
            raise SceneExperimentError(f"cannot read scene image: {image_path}") from exc
        if image_size != config.native_image_size:
            raise SceneExperimentError(
                f"scene image size mismatch: expected {config.native_image_size}, got {image_size}"
            )
        actual_counts[split] += 1

    if actual_counts != dict(config.expected_split_counts):
        raise SceneExperimentError("scene manifest split counts do not match base_split_v1")
    return actual_counts
