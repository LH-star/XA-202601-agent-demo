"""Reproducible training, test evaluation, and ONNX export for formal detectors."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import importlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import yaml
from PIL import Image

from detection.preprocessing import letterbox_bgr_to_rgb_chw_float32


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SPLITS = ("train", "val", "test")
_SENSORS = {"IR": "det_ir", "SAR": "det_sar"}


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
    if model_id != f"{detector_id}_v1":
        raise DetectionExperimentError("model_id must be the versioned detector_id")
    dataset_version = _required_text(raw, "dataset_version")
    if dataset_version != "base_split_v1":
        raise DetectionExperimentError("dataset_version must be base_split_v1")
    process_version = _required_text(raw, "process_version")
    if process_version != "raw":
        raise DetectionExperimentError("process_version must be raw for the formal baseline")

    model_input_size = _positive_int(raw, "model_input_size")
    return DetectionExperimentConfig(
        source_path=config_path.resolve(),
        model_id=model_id,
        detector_id=detector_id,
        version=_required_text(raw, "version"),
        sensor_type=sensor_type,
        dataset_version=dataset_version,
        process_version=process_version,
        data_path=_repository_path(raw, "data_path"),
        expected_split_counts=_expected_counts(raw),
        base_model=_required_text(raw, "base_model"),
        native_image_size=_native_image_size(raw),
        model_input_size=model_input_size,
        epochs=_positive_int(raw, "epochs"),
        batch=_positive_int(raw, "batch"),
        workers=_positive_int(raw, "workers", zero_allowed=True),
        seed=_positive_int(raw, "seed", zero_allowed=True),
        device=_required_text(raw, "device"),
        run_project=_repository_path(raw, "run_project"),
        run_name=_required_text(raw, "run_name"),
        output_root=_repository_path(raw, "artifact_dir"),
        onnx_opset=_positive_int(raw, "onnx_opset"),
        onnx_simplify=_required_bool(raw, "onnx_simplify"),
        preprocess=_validate_preprocess(raw, model_input_size),
        postprocess=_validate_postprocess(raw),
    )


def _validate_sensor_view(config: DetectionExperimentConfig) -> None:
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


def _write_onnx_handoff(config: DetectionExperimentConfig, *, overwrite: bool) -> tuple[Path, Path, Path]:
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
    try:
        output_values = session.run(None, {str(input_spec["name"]): reference_input})
    except Exception as exc:
        raise DetectionExperimentError(f"ONNX Runtime reference inference failed: {exc}") from exc
    reference_output = np.asarray(output_values[0])
    if reference_output.dtype.name != output_spec["dtype"]:
        raise DetectionExperimentError("ONNX output dtype does not match the exported tensor metadata")
    if tuple(output_spec["shape"]) != reference_output.shape:
        raise DetectionExperimentError("ONNX output shape does not match the exported tensor metadata")
    if not np.isfinite(reference_input).all() or not np.isfinite(reference_output).all():
        raise DetectionExperimentError("formal ONNX reference tensors must not contain NaN or Infinity")

    _write_numpy(config.reference_input_path, reference_input, overwrite=overwrite)
    _write_numpy(config.reference_output_path, reference_output, overwrite=overwrite)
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
        "inputs": [input_spec],
        "outputs": [output_spec],
        "runtime_check": {
            "enabled": True,
            "input": _relative_artifact_path(config.reference_input_path),
            "output": _relative_artifact_path(config.reference_output_path),
            "atol": 1e-5,
            "rtol": 1e-3,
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
    _validate_sensor_view(config)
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
    run_dir = _result_save_dir(result)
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
    model = yolo_factory(str(weight))
    result = model.val(
        data=str(config.data_path),
        split="test",
        imgsz=config.model_input_size,
        batch=config.batch,
        workers=config.workers,
        device=config.device,
    )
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
    spec_path, reference_input_path, reference_output_path = _write_onnx_handoff(
        config, overwrite=overwrite
    )
    return ExportResult(
        config.onnx_path,
        (config.model_input_size, config.model_input_size),
        config.onnx_opset,
        spec_path,
        reference_input_path,
        reference_output_path,
    )
