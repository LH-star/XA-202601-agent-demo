"""Reproducible training, test evaluation, and ONNX export for formal detectors."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import hashlib
import importlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml
from PIL import Image

from detection.preprocessing import letterbox_bgr_to_rgb_chw_float32
from tools.build_sensor_yolo_views import EXPECTED_SENSOR_COUNTS


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SPLITS = ("train", "val", "test")
_SENSORS = {"IR": "det_ir", "SAR": "det_sar"}
_EXPORTABLE_MODEL_IDS = {
    "IR": {"det_ir_v1", "det_ir_opt_v1"},
    "SAR": {"det_sar_v1", "det_sar_opt_v1"},
}
_FORMAL_NATIVE_IMAGE_SIZE = (640, 512)
_FORMAL_MODEL_INPUT_SIZE = 640
_FORMAL_SEED = 20260705
_FROZEN_SPLIT_MANIFEST = REPOSITORY_ROOT / "docs" / "base_split_manifest.csv"
_FROZEN_SPLIT_CONFIG = REPOSITORY_ROOT / "configs" / "data_split_v1.yaml"


class DetectionExperimentError(ValueError):
    """Raised when a formal detector experiment cannot be reproduced safely."""


@dataclass(frozen=True, slots=True)
class DetectionExperimentConfig:
    source_path: Path
    model_id: str
    detector_id: str
    version: str
    sensor_type: str
    dataset_version: str
    process_version: str
    data_path: Path
    expected_split_counts: dict[str, int]
    base_model: str
    native_image_size: tuple[int, int]
    model_input_size: int
    epochs: int
    batch: int
    workers: int
    seed: int
    device: str
    run_project: Path
    run_name: str
    output_root: Path
    onnx_opset: int
    onnx_simplify: bool
    preprocess: dict[str, object]
    postprocess: dict[str, object]

    @property
    def weight_path(self) -> Path:
        return self.output_root / "model.pt"

    @property
    def metrics_path(self) -> Path:
        return self.output_root / "metrics.json"

    @property
    def onnx_path(self) -> Path:
        return self.output_root / "model.onnx"

    @property
    def spec_path(self) -> Path:
        return self.output_root / "model_spec.yaml"

    @property
    def reference_input_path(self) -> Path:
        return self.output_root / "reference_input.npy"

    @property
    def reference_output_path(self) -> Path:
        return self.output_root / "reference_output.npy"

    def with_paths(
        self,
        *,
        data_path: Path,
        output_root: Path,
        run_project: Path | None = None,
    ) -> "DetectionExperimentConfig":
        return replace(
            self,
            data_path=data_path,
            output_root=output_root,
            run_project=run_project if run_project is not None else self.run_project,
        )


@dataclass(frozen=True, slots=True)
class TrainResult:
    weight_path: Path
    metrics_path: Path
    report: dict[str, object]


@dataclass(frozen=True, slots=True)
class ExportResult:
    onnx_path: Path
    input_size: tuple[int, int]
    opset: int
    spec_path: Path
    reference_input_path: Path
    reference_output_path: Path


def _required_text(raw: Mapping[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DetectionExperimentError(f"{key} must be a non-empty string")
    return value.strip()


def _positive_int(raw: Mapping[str, object], key: str, *, zero_allowed: bool = False) -> int:
    value = raw.get(key)
    minimum = 0 if zero_allowed else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        comparison = "non-negative" if zero_allowed else "positive"
        raise DetectionExperimentError(f"{key} must be a {comparison} integer")
    return value


def _repository_path(raw: Mapping[str, object], key: str) -> Path:
    value = _required_text(raw, key)
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise DetectionExperimentError(f"{key} must be a repository-relative path")
    return REPOSITORY_ROOT / path


def _native_image_size(raw: Mapping[str, object]) -> tuple[int, int]:
    value = raw.get("native_image_size")
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in value)
    ):
        raise DetectionExperimentError("native_image_size must be [width, height] with positive integers")
    return value[0], value[1]


def _frozen_class_names() -> dict[int, str]:
    try:
        split_config = yaml.safe_load(_FROZEN_SPLIT_CONFIG.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DetectionExperimentError(
            f"cannot read frozen split config: {_FROZEN_SPLIT_CONFIG}"
        ) from exc
    classes = split_config.get("classes") if isinstance(split_config, dict) else None
    if not isinstance(classes, list) or not classes or not all(
        isinstance(name, str) and name for name in classes
    ):
        raise DetectionExperimentError("frozen split config must contain non-empty classes")
    return dict(enumerate(classes))


def _parse_class_names(value: object) -> dict[int, str]:
    if isinstance(value, list):
        entries = list(enumerate(value))
    elif isinstance(value, dict):
        entries = list(value.items())
    else:
        raise DetectionExperimentError("dataset YAML names must be a list or mapping")
    names: dict[int, str] = {}
    for raw_key, raw_name in entries:
        if isinstance(raw_key, bool) or not isinstance(raw_key, int):
            raise DetectionExperimentError("dataset YAML names keys must be integers")
        if not isinstance(raw_name, str) or not raw_name:
            raise DetectionExperimentError("dataset YAML names values must be non-empty strings")
        names[raw_key] = raw_name
    if sorted(names) != list(range(len(names))):
        raise DetectionExperimentError("dataset YAML names keys must be contiguous from zero")
    return names


def _frozen_sensor_records(manifest_path: Path, sensor_type: str) -> dict[str, list[dict[str, str]]]:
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
                raise DetectionExperimentError("frozen manifest has missing required fields")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DetectionExperimentError(f"cannot read frozen manifest: {manifest_path}") from exc

    records = {split: [] for split in _SPLITS}
    for row in rows:
        if row.get("sensor_type") != sensor_type:
            continue
        split = row.get("split")
        filename = row.get("filename")
        image_sha = row.get("image_sha256")
        label_sha = row.get("label_sha256")
        if split not in records or not all(
            isinstance(value, str) and value for value in (filename, image_sha, label_sha)
        ):
            raise DetectionExperimentError("frozen manifest contains an invalid sensor record")
        records[split].append(
            {
                "filename": filename,
                "image_sha256": image_sha,
                "label_sha256": label_sha,
            }
        )
    for entries in records.values():
        entries.sort(key=lambda record: record["filename"])
    return records


def _validate_frozen_sensor_view(
    dataset_path: Path,
    sensor_type: str,
    manifest_path: Path,
    expected_names: Mapping[int, str],
    native_image_size: tuple[int, int] = _FORMAL_NATIVE_IMAGE_SIZE,
    *,
    decode_splits: Sequence[str] = _SPLITS,
) -> None:
    """Bind a published sensor view to the immutable split manifest and hashes."""
    decoded = frozenset(decode_splits)
    if not decoded.issubset(_SPLITS):
        raise DetectionExperimentError("decode_splits contains an invalid split")
    view_root = dataset_path.parent
    try:
        dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DetectionExperimentError(f"cannot read dataset YAML: {dataset_path}") from exc
    if not isinstance(dataset, dict):
        raise DetectionExperimentError("dataset YAML must be a mapping")
    if _parse_class_names(dataset.get("names")) != dict(expected_names):
        raise DetectionExperimentError("dataset YAML names do not match frozen class configuration")

    records = _frozen_sensor_records(manifest_path, sensor_type)
    dataset_root = view_root.parent.parent
    for split in _SPLITS:
        list_name = dataset.get(split)
        if not isinstance(list_name, str) or list_name != f"{split}.txt":
            raise DetectionExperimentError(f"dataset YAML must reference canonical {split}.txt")
        expected = "".join(
            f"./../../images/{split}/{record['filename']}\n" for record in records[split]
        )
        list_path = view_root / list_name
        try:
            actual = list_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise DetectionExperimentError(f"cannot read {split} list: {list_path}") from exc
        if actual != expected:
            raise DetectionExperimentError(f"{split} list does not match frozen manifest")

        for record in records[split]:
            image_path = dataset_root / "images" / split / record["filename"]
            label_path = dataset_root / "labels" / split / f"{Path(record['filename']).stem}.txt"
            if _sha256(image_path) != record["image_sha256"]:
                raise DetectionExperimentError(f"image hash mismatch: {image_path}")
            if _sha256(label_path) != record["label_sha256"]:
                raise DetectionExperimentError(f"label hash mismatch: {label_path}")
            if split in decoded:
                try:
                    with Image.open(image_path) as image:
                        actual_size = image.size
                except (OSError, ValueError) as exc:
                    raise DetectionExperimentError(f"cannot read sensor image: {image_path}") from exc
                if actual_size != native_image_size:
                    raise DetectionExperimentError(
                        f"native image size mismatch: expected {native_image_size}, got {actual_size}"
                    )


def _expected_counts(raw: Mapping[str, object]) -> dict[str, int]:
    value = raw.get("expected_split_counts")
    if not isinstance(value, dict) or set(value) != set(_SPLITS):
        raise DetectionExperimentError("expected_split_counts must define train, val, test")
    result: dict[str, int] = {}
    for split in _SPLITS:
        count = value[split]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise DetectionExperimentError(f"expected_split_counts.{split} must be positive")
        result[split] = count
    return result


def _required_bool(raw: Mapping[str, object], key: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise DetectionExperimentError(f"{key} must be a boolean")
    return value


def _required_mapping(raw: Mapping[str, object], key: str) -> dict[str, object]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise DetectionExperimentError(f"{key} must be a mapping")
    return dict(value)


def _validate_preprocess(raw: Mapping[str, object], model_input_size: int) -> dict[str, object]:
    expected = {
        "resize": f"letterbox_to_model_input_{model_input_size}x{model_input_size}",
        "interpolation": "bilinear",
        "padding": 114,
        "color_space": "RGB",
        "channels": 3,
        "normalize": "divide_by_255",
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "layout_transform": "HWC_TO_CHW",
    }
    value = _required_mapping(raw, "preprocess")
    if value != expected:
        raise DetectionExperimentError("preprocess must match the frozen YOLO v1 input contract")
    return value


def _validate_postprocess(raw: Mapping[str, object]) -> dict[str, object]:
    expected = {
        "decode": "ultralytics_yolo",
        "nms": "host",
        "sigmoid": "model_defined",
        "softmax": False,
        "coordinate_restore": "original_xyxy_pixels",
    }
    value = _required_mapping(raw, "postprocess")
    if value != expected:
        raise DetectionExperimentError("postprocess must match the frozen YOLO v1 output contract")
    return value


def load_experiment_config(path: str | Path) -> DetectionExperimentConfig:
    """Load a model-owned configuration without requiring local data or weights."""
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DetectionExperimentError(f"cannot read experiment config: {config_path}") from exc
    if not isinstance(raw, dict):
        raise DetectionExperimentError("experiment config must be a mapping")

    sensor_type = _required_text(raw, "sensor_type")
    expected_detector = _SENSORS.get(sensor_type)
    if expected_detector is None:
        raise DetectionExperimentError("sensor_type must be IR or SAR")
    detector_id = _required_text(raw, "detector_id")
    if detector_id != expected_detector:
        raise DetectionExperimentError(
            f"detector_id {detector_id!r} does not match sensor_type {sensor_type!r}"
        )
    model_id = _required_text(raw, "model_id")
    if model_id not in _EXPORTABLE_MODEL_IDS[sensor_type]:
        raise DetectionExperimentError(
            "model_id must be the formal or optimized-base versioned detector_id"
        )
    dataset_version = _required_text(raw, "dataset_version")
    if dataset_version != "base_split_v1":
        raise DetectionExperimentError("dataset_version must be base_split_v1")
    process_version = _required_text(raw, "process_version")
    if process_version != "raw":
        raise DetectionExperimentError("process_version must be raw for the formal baseline")

    model_input_size = _positive_int(raw, "model_input_size")
    native_image_size = _native_image_size(raw)
    data_path = _repository_path(raw, "data_path")
    expected_data_path = (
        REPOSITORY_ROOT / "artifacts" / "yolo_dataset" / "views" / sensor_type.lower() / "dataset.yaml"
    )
    if data_path != expected_data_path:
        raise DetectionExperimentError("data_path must use the canonical frozen sensor view")
    if native_image_size != _FORMAL_NATIVE_IMAGE_SIZE:
        raise DetectionExperimentError(
            f"native_image_size must be {_FORMAL_NATIVE_IMAGE_SIZE} for the formal baseline"
        )
    if model_input_size != _FORMAL_MODEL_INPUT_SIZE:
        raise DetectionExperimentError(
            f"model_input_size must be {_FORMAL_MODEL_INPUT_SIZE} for the formal baseline"
        )
    expected_counts = dict(EXPECTED_SENSOR_COUNTS[sensor_type])
    if _expected_counts(raw) != expected_counts:
        raise DetectionExperimentError("expected_split_counts must match the frozen sensor view")
    seed = _positive_int(raw, "seed", zero_allowed=True)
    if seed != _FORMAL_SEED:
        raise DetectionExperimentError(f"seed must be {_FORMAL_SEED} for the formal baseline")
    return DetectionExperimentConfig(
        source_path=config_path.resolve(),
        model_id=model_id,
        detector_id=detector_id,
        version=_required_text(raw, "version"),
        sensor_type=sensor_type,
        dataset_version=dataset_version,
        process_version=process_version,
        data_path=data_path,
        expected_split_counts=expected_counts,
        base_model=_required_text(raw, "base_model"),
        native_image_size=native_image_size,
        model_input_size=model_input_size,
        epochs=_positive_int(raw, "epochs"),
        batch=_positive_int(raw, "batch"),
        workers=_positive_int(raw, "workers", zero_allowed=True),
        seed=seed,
        device=_required_text(raw, "device"),
        run_project=_repository_path(raw, "run_project"),
        run_name=_required_text(raw, "run_name"),
        output_root=_repository_path(raw, "artifact_dir"),
        onnx_opset=_positive_int(raw, "onnx_opset"),
        onnx_simplify=_required_bool(raw, "onnx_simplify"),
        preprocess=_validate_preprocess(raw, model_input_size),
        postprocess=_validate_postprocess(raw),
    )


def _validate_sensor_view(
    config: DetectionExperimentConfig,
    *,
    decode_splits: Sequence[str] = _SPLITS,
) -> None:
    if not config.data_path.is_file():
        raise DetectionExperimentError(f"dataset YAML does not exist: {config.data_path}")
    try:
        data = yaml.safe_load(config.data_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DetectionExperimentError(f"cannot read dataset YAML: {config.data_path}") from exc
    if not isinstance(data, dict):
        raise DetectionExperimentError("dataset YAML must be a mapping")

    expected_parent = config.sensor_type.lower()
    if config.data_path.parent.name.casefold() != expected_parent:
        raise DetectionExperimentError(
            f"dataset YAML must live in the canonical {expected_parent} sensor view"
        )
    for split, expected_count in config.expected_split_counts.items():
        value = data.get(split)
        if not isinstance(value, str) or not value:
            raise DetectionExperimentError(f"dataset YAML missing {split} list")
        list_path = config.data_path.parent / value
        try:
            entries = [line for line in list_path.read_text(encoding="utf-8").splitlines() if line]
        except (OSError, UnicodeError) as exc:
            raise DetectionExperimentError(f"cannot read {split} list: {list_path}") from exc
        if len(entries) != expected_count:
            raise DetectionExperimentError(
                f"{split} count mismatch: expected {expected_count}, got {len(entries)}"
            )
    canonical_dataset_path = (
        REPOSITORY_ROOT
        / "artifacts"
        / "yolo_dataset"
        / "views"
        / config.sensor_type.lower()
        / "dataset.yaml"
    )
    if config.data_path.resolve() == canonical_dataset_path.resolve():
        _validate_frozen_sensor_view(
            config.data_path,
            config.sensor_type,
            _FROZEN_SPLIT_MANIFEST,
            _frozen_class_names(),
            config.native_image_size,
            decode_splits=decode_splits,
        )


def _default_yolo_factory(model_source: str) -> Any:
    try:
        yolo = importlib.import_module("ultralytics").YOLO
    except (ImportError, AttributeError) as exc:
        raise DetectionExperimentError(
            "Ultralytics is unavailable; run python -m pip install -r detection/requirements.txt"
        ) from exc
    return yolo(model_source)


def _finite_metric(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise DetectionExperimentError(f"{name} must be a finite number")
    return float(value)


def _metric_from_mapping(raw: Mapping[str, object], name: str, keys: tuple[str, ...]) -> float:
    for key in keys:
        if key in raw:
            return _finite_metric(raw[key], name)
    raise DetectionExperimentError(f"training result does not provide {name}")


def collect_detection_metrics(metrics: object, *, split: str, model_id: str) -> dict[str, object]:
    """Normalize Ultralytics metrics into the repository's JSON-safe report shape."""
    if split not in _SPLITS:
        raise DetectionExperimentError(f"invalid evaluation split: {split}")
    if isinstance(metrics, Mapping):
        normalized = {
            "precision": _metric_from_mapping(metrics, "precision", ("metrics/precision(B)", "precision")),
            "recall": _metric_from_mapping(metrics, "recall", ("metrics/recall(B)", "recall")),
            "map50": _metric_from_mapping(metrics, "map50", ("metrics/mAP50(B)", "map50")),
            "map50_95": _metric_from_mapping(metrics, "map50_95", ("metrics/mAP50-95(B)", "map50_95")),
        }
        speed = {}
    else:
        box = getattr(metrics, "box", None)
        if box is None:
            raise DetectionExperimentError("evaluation result does not provide box metrics")
        normalized = {
            "precision": _finite_metric(getattr(box, "mp", None), "precision"),
            "recall": _finite_metric(getattr(box, "mr", None), "recall"),
            "map50": _finite_metric(getattr(box, "map50", None), "map50"),
            "map50_95": _finite_metric(getattr(box, "map", None), "map50_95"),
        }
        raw_speed = getattr(metrics, "speed", {})
        speed = {
            str(key): _finite_metric(value, f"speed.{key}")
            for key, value in raw_speed.items()
        } if isinstance(raw_speed, Mapping) else {}
    return {"model_id": model_id, "split": split, "metrics": normalized, "speed_ms": speed}


def _write_json(path: Path, payload: Mapping[str, object], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise DetectionExperimentError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _copy_artifact(source: Path, destination: Path, *, overwrite: bool) -> None:
    if not source.is_file():
        raise DetectionExperimentError(f"expected artifact does not exist: {source}")
    if source.absolute() == destination.absolute():
        return
    if destination.exists() and not overwrite:
        raise DetectionExperimentError(f"refusing to overwrite existing artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _write_numpy(path: Path, value: np.ndarray, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise DetectionExperimentError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, value, allow_pickle=False)


def _relative_artifact_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return path.name


def _load_first_test_image(config: DetectionExperimentConfig) -> tuple[Path, np.ndarray]:
    test_list = config.data_path.parent / "test.txt"
    try:
        entries = [line.strip() for line in test_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeError) as exc:
        raise DetectionExperimentError(f"cannot read test list: {test_list}") from exc
    if not entries:
        raise DetectionExperimentError("test list must contain a reference image")
    source = Path(entries[0])
    if not source.is_absolute():
        source = (config.data_path.parent / source).resolve()
    try:
        with Image.open(source) as image:
            value = np.asarray(image.convert("RGB"))
    except (OSError, ValueError) as exc:
        raise DetectionExperimentError(f"cannot read reference image: {source}") from exc
    return source, value


def _onnx_tensor_spec(info: object) -> dict[str, object]:
    name = getattr(info, "name", None)
    shape = getattr(info, "shape", None)
    dtype = getattr(info, "type", None)
    dtype_map = {
        "tensor(float)": "float32",
        "tensor(float16)": "float16",
        "tensor(double)": "float64",
    }
    if not isinstance(name, str) or not name or not isinstance(shape, list) or dtype not in dtype_map:
        raise DetectionExperimentError("ONNX tensor metadata is not supported by Contracts v1")
    if any(isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0 for dimension in shape):
        raise DetectionExperimentError("formal detector ONNX must use fixed positive tensor dimensions")
    return {"name": name, "shape": list(shape), "dtype": dtype_map[dtype]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_environment() -> dict[str, str]:
    try:
        torch = importlib.import_module("torch")
        ultralytics = importlib.import_module("ultralytics")
        cv2 = importlib.import_module("cv2")
    except ImportError as exc:
        raise DetectionExperimentError(
            "formal detector provenance requires torch, ultralytics, and opencv"
        ) from exc
    raw_versions = {
        "python": sys.version.split()[0],
        "torch": getattr(torch, "__version__", None),
        "ultralytics": getattr(ultralytics, "__version__", None),
        "opencv": getattr(cv2, "__version__", None),
    }
    if not all(value is not None and str(value) for value in raw_versions.values()):
        raise DetectionExperimentError("formal detector environment version is unavailable")
    return {name: str(value) for name, value in raw_versions.items()}


def _provenance(config: DetectionExperimentConfig) -> dict[str, object]:
    return {
        "config_sha256": _sha256(config.source_path),
        "base_split_manifest_sha256": _sha256(_FROZEN_SPLIT_MANIFEST),
        "environment": _runtime_environment(),
    }


def _pytorch_output_for_reference(pytorch_model: object, reference_input: np.ndarray) -> np.ndarray:
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise DetectionExperimentError("torch is unavailable for PyTorch to ONNX alignment") from exc
    model = getattr(pytorch_model, "eval", None)
    if not callable(model):
        raise DetectionExperimentError("exported detector does not expose an evaluable PyTorch model")
    pytorch_model.eval()
    try:
        with torch.inference_mode():
            value = pytorch_model(torch.from_numpy(reference_input))
    except Exception as exc:
        raise DetectionExperimentError(f"PyTorch reference inference failed: {exc}") from exc
    if isinstance(value, (tuple, list)):
        if not value:
            raise DetectionExperimentError("PyTorch reference inference returned no outputs")
        value = value[0]
    if not isinstance(value, torch.Tensor):
        raise DetectionExperimentError("PyTorch reference inference must return a tensor output")
    return value.detach().cpu().numpy()


def _write_onnx_handoff(
    config: DetectionExperimentConfig,
    *,
    pytorch_model: object,
    weight_path: Path,
    overwrite: bool,
) -> tuple[Path, Path, Path]:
    try:
        ort = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise DetectionExperimentError(
            "onnxruntime is unavailable; install -r deployment/requirements.txt before formal export"
        ) from exc
    _validate_sensor_view(config)
    source_path, source_image = _load_first_test_image(config)
    reference_input = letterbox_bgr_to_rgb_chw_float32(source_image, config.model_input_size)
    try:
        session = ort.InferenceSession(str(config.onnx_path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise DetectionExperimentError(f"unable to load exported ONNX with ONNX Runtime: {exc}") from exc
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise DetectionExperimentError("Contracts v1 detector ONNX must expose one input and one output")
    input_spec = _onnx_tensor_spec(inputs[0])
    output_spec = _onnx_tensor_spec(outputs[0])
    if tuple(input_spec["shape"]) != reference_input.shape:
        raise DetectionExperimentError(
            f"reference input shape {reference_input.shape} does not match ONNX input {input_spec['shape']}"
        )
    pytorch_output = _pytorch_output_for_reference(pytorch_model, reference_input)
    try:
        output_values = session.run(None, {str(input_spec["name"]): reference_input})
    except Exception as exc:
        raise DetectionExperimentError(f"ONNX Runtime reference inference failed: {exc}") from exc
    onnx_output = np.asarray(output_values[0])
    if onnx_output.dtype.name != output_spec["dtype"]:
        raise DetectionExperimentError("ONNX output dtype does not match the exported tensor metadata")
    if tuple(output_spec["shape"]) != onnx_output.shape:
        raise DetectionExperimentError("ONNX output shape does not match the exported tensor metadata")
    if pytorch_output.shape != onnx_output.shape or pytorch_output.dtype != onnx_output.dtype:
        raise DetectionExperimentError("PyTorch and ONNX outputs differ in shape or dtype")
    if not np.isfinite(reference_input).all() or not np.isfinite(pytorch_output).all() or not np.isfinite(onnx_output).all():
        raise DetectionExperimentError("formal ONNX reference tensors must not contain NaN or Infinity")
    atol = 1e-5
    rtol = 1e-3
    if not np.allclose(pytorch_output, onnx_output, atol=atol, rtol=rtol):
        raise DetectionExperimentError("PyTorch and ONNX outputs differ beyond frozen tolerances")

    _write_numpy(config.reference_input_path, reference_input, overwrite=overwrite)
    _write_numpy(config.reference_output_path, pytorch_output, overwrite=overwrite)
    spec = {
        "model_id": config.model_id,
        "detector_id": config.detector_id,
        "version": config.version,
        "owner": "student_4",
        "backend": "onnxruntime_cpu",
        "training_framework": "pytorch",
        "opset_version": config.onnx_opset,
        "dataset_version": config.dataset_version,
        "artifact_path": _relative_artifact_path(config.onnx_path),
        "config_path": _relative_artifact_path(config.source_path),
        "sha256": _sha256(config.onnx_path),
        "pytorch_weight_sha256": _sha256(weight_path),
        "provenance": _provenance(config),
        "inputs": [input_spec],
        "outputs": [output_spec],
        "runtime_check": {
            "enabled": True,
            "input": _relative_artifact_path(config.reference_input_path),
            "output": _relative_artifact_path(config.reference_output_path),
            "reference_backend": "pytorch",
            "atol": atol,
            "rtol": rtol,
        },
        "preprocess": config.preprocess,
        "postprocess": config.postprocess,
        "reference_source": _relative_artifact_path(source_path),
        "export_command": f"python -m detection.export_onnx --config {_relative_artifact_path(config.source_path)}",
    }
    if config.spec_path.exists() and not overwrite:
        raise DetectionExperimentError(f"refusing to overwrite existing artifact: {config.spec_path}")
    config.spec_path.parent.mkdir(parents=True, exist_ok=True)
    config.spec_path.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return config.spec_path, config.reference_input_path, config.reference_output_path


def _result_save_dir(result: object) -> Path:
    save_dir = getattr(result, "save_dir", None)
    if not isinstance(save_dir, (str, Path)):
        raise DetectionExperimentError("training result does not expose save_dir")
    return Path(save_dir)


def _require_expected_save_dir(result: object, expected: Path, *, operation: str) -> Path:
    actual = _result_save_dir(result)
    if actual.resolve() != expected.resolve():
        raise DetectionExperimentError(
            f"unexpected {operation} save directory: expected {expected}, got {actual}"
        )
    return actual


def _training_report(config: DetectionExperimentConfig, result: object) -> dict[str, object]:
    raw_metrics = getattr(result, "results_dict", None)
    if not isinstance(raw_metrics, Mapping):
        raise DetectionExperimentError("training result does not expose results_dict")
    report = collect_detection_metrics(raw_metrics, split="val", model_id=config.model_id)
    report.update(
        {
            "model_version": config.version,
            "detector_id": config.detector_id,
            "sensor_type": config.sensor_type,
            "dataset_version": config.dataset_version,
            "process_version": config.process_version,
            "native_image_size": list(config.native_image_size),
            "model_input_size": [config.model_input_size, config.model_input_size],
            "seed": config.seed,
            "weight_sha256": _sha256(config.weight_path),
            "provenance": _provenance(config),
        }
    )
    return report


def train_detector(
    config: DetectionExperimentConfig,
    *,
    yolo_factory: Callable[[str], Any] = _default_yolo_factory,
    overwrite: bool = False,
) -> TrainResult:
    """Train one detector from its frozen sensor-only view and preserve best.pt."""
    _validate_sensor_view(config, decode_splits=("train", "val"))
    run_directory = config.run_project / config.run_name
    if run_directory.exists():
        raise DetectionExperimentError(f"run directory already exists: {run_directory}")
    model = yolo_factory(config.base_model)
    result = model.train(
        data=str(config.data_path),
        imgsz=config.model_input_size,
        epochs=config.epochs,
        batch=config.batch,
        workers=config.workers,
        seed=config.seed,
        device=config.device,
        project=str(config.run_project),
        name=config.run_name,
        exist_ok=False,
    )
    run_dir = _require_expected_save_dir(result, run_directory, operation="training")
    _copy_artifact(run_dir / "weights" / "best.pt", config.weight_path, overwrite=overwrite)
    report = _training_report(config, result)
    _write_json(config.metrics_path, report, overwrite=overwrite)
    return TrainResult(config.weight_path, config.metrics_path, report)


def evaluate_detector(
    config: DetectionExperimentConfig,
    *,
    weight_path: str | Path | None = None,
    yolo_factory: Callable[[str], Any] = _default_yolo_factory,
    overwrite: bool = False,
) -> Path:
    """Evaluate one saved detector once on its frozen sensor-specific test split."""
    _validate_sensor_view(config)
    weight = Path(weight_path) if weight_path is not None else config.weight_path
    if not weight.is_file():
        raise DetectionExperimentError(f"detector weight does not exist: {weight}")
    evaluation_name = f"{config.run_name}_test"
    evaluation_directory = config.run_project / evaluation_name
    if evaluation_directory.exists() and not overwrite:
        raise DetectionExperimentError(
            f"evaluation directory already exists: {evaluation_directory}"
        )
    model = yolo_factory(str(weight))
    result = model.val(
        data=str(config.data_path),
        split="test",
        imgsz=config.model_input_size,
        batch=config.batch,
        workers=config.workers,
        device=config.device,
        project=str(config.run_project),
        name=evaluation_name,
        exist_ok=overwrite,
    )
    _require_expected_save_dir(result, evaluation_directory, operation="evaluation")
    report = collect_detection_metrics(result, split="test", model_id=config.model_id)
    report.update(
        {
            "model_version": config.version,
            "detector_id": config.detector_id,
            "sensor_type": config.sensor_type,
            "dataset_version": config.dataset_version,
            "process_version": config.process_version,
            "native_image_size": list(config.native_image_size),
            "model_input_size": [config.model_input_size, config.model_input_size],
            "seed": config.seed,
            "weight_sha256": _sha256(weight),
            "provenance": _provenance(config),
        }
    )
    target = config.output_root / "metrics_test.json"
    _write_json(target, report, overwrite=overwrite)
    return target


def export_detector_onnx(
    config: DetectionExperimentConfig,
    *,
    weight_path: str | Path | None = None,
    yolo_factory: Callable[[str], Any] = _default_yolo_factory,
    overwrite: bool = False,
) -> ExportResult:
    """Export a trained detector and copy the returned ONNX artifact to its model directory."""
    weight = Path(weight_path) if weight_path is not None else config.weight_path
    if not weight.is_file():
        raise DetectionExperimentError(f"detector weight does not exist: {weight}")
    for artifact in (
        config.onnx_path,
        config.spec_path,
        config.reference_input_path,
        config.reference_output_path,
    ):
        if artifact.exists() and not overwrite:
            raise DetectionExperimentError(f"refusing to overwrite existing artifact: {artifact}")
    model = yolo_factory(str(weight))
    exported = Path(
        str(
            model.export(
                format="onnx",
                imgsz=config.model_input_size,
                opset=config.onnx_opset,
                dynamic=False,
                simplify=config.onnx_simplify,
            )
        )
    )
    _copy_artifact(exported, config.onnx_path, overwrite=overwrite)
    pytorch_model = getattr(model, "model", None)
    spec_path, reference_input_path, reference_output_path = _write_onnx_handoff(
        config,
        pytorch_model=pytorch_model,
        weight_path=weight,
        overwrite=overwrite,
    )
    return ExportResult(
        config.onnx_path,
        (config.model_input_size, config.model_input_size),
        config.onnx_opset,
        spec_path,
        reference_input_path,
        reference_output_path,
    )
