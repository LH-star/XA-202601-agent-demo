"""Create auditable real-image reference tensors for an incremental detector candidate."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from detection.preprocessing import letterbox_bgr_to_rgb_chw_float32


class CandidateReferenceError(ValueError):
    """Raised when a candidate reference cannot be made reproducibly."""


@dataclass(frozen=True, slots=True)
class CandidateReferenceResult:
    input_path: Path
    output_path: Path
    metadata_path: Path
    metadata: dict[str, object]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(path: Path, field_name: str) -> None:
    if not path.is_file():
        raise CandidateReferenceError(f"{field_name} does not exist: {path}")


def _sensor_from_filename(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("ir_"):
        return "IR"
    if name.startswith("sar_"):
        return "SAR"
    raise CandidateReferenceError(f"image filename must start with ir_ or sar_: {path.name}")


def _validate_sensor(sensor_type: str, image_path: Path) -> str:
    sensor = sensor_type.upper()
    if sensor not in {"IR", "SAR"}:
        raise CandidateReferenceError("sensor_type must be IR or SAR")
    actual = _sensor_from_filename(image_path)
    if actual != sensor:
        raise CandidateReferenceError(
            f"image filename sensor {actual} does not match sensor {sensor}"
        )
    return sensor


def _load_image(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            # This must match pipeline.ascend_formal.load_ascend_image_input.
            value = np.asarray(image.convert("L"))
    except (OSError, ValueError) as exc:
        raise CandidateReferenceError(f"unable to decode image: {path}") from exc
    if value.size == 0:
        raise CandidateReferenceError(f"image is empty: {path}")
    return value


def _load_class_names(path: Path) -> tuple[str, ...]:
    _require_file(path, "classes file")
    values = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if not values:
        raise CandidateReferenceError("classes file must contain at least one class")
    if len(set(values)) != len(values):
        raise CandidateReferenceError("classes file must not contain duplicate names")
    return values


def _load_default_yolo(weight_path: Path) -> object:
    try:
        ultralytics = importlib.import_module("ultralytics")
    except ImportError as exc:
        raise CandidateReferenceError("ultralytics is required to load a candidate checkpoint") from exc
    yolo = getattr(ultralytics, "YOLO", None)
    if not callable(yolo):
        raise CandidateReferenceError("ultralytics.YOLO is unavailable")
    return yolo(str(weight_path))


def _run_pytorch(model_owner: object, value: np.ndarray) -> np.ndarray:
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise CandidateReferenceError("torch is required to run a candidate checkpoint") from exc
    model = getattr(model_owner, "model", None)
    if model is None or not callable(getattr(model, "eval", None)):
        raise CandidateReferenceError("candidate checkpoint does not expose an evaluable model")
    model.eval()
    try:
        with torch.inference_mode():
            output = model(torch.from_numpy(value))
    except Exception as exc:
        raise CandidateReferenceError(f"candidate PyTorch inference failed: {exc}") from exc
    if isinstance(output, (tuple, list)):
        if not output:
            raise CandidateReferenceError("candidate PyTorch inference returned no outputs")
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise CandidateReferenceError("candidate PyTorch inference must return a tensor")
    return np.asarray(output.detach().cpu().numpy())


def _run_onnx(onnx_path: Path, value: np.ndarray) -> np.ndarray:
    try:
        onnxruntime = importlib.import_module("onnxruntime")
        session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise CandidateReferenceError(f"unable to initialize ONNX Runtime: {exc}") from exc
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise CandidateReferenceError("candidate ONNX must expose exactly one input and one output")
    input_shape = tuple(int(item) for item in inputs[0].shape)
    if input_shape != value.shape:
        raise CandidateReferenceError(
            f"candidate ONNX input shape {input_shape} does not match reference tensor {value.shape}"
        )
    try:
        result = session.run(None, {str(inputs[0].name): value})
    except Exception as exc:
        raise CandidateReferenceError(f"candidate ONNX inference failed: {exc}") from exc
    return np.asarray(result[0])


def _write_array(path: Path, value: np.ndarray, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise CandidateReferenceError(f"refusing to overwrite existing artifact: {path}")
    np.save(path, value, allow_pickle=False)


def _update_model_spec(
    path: Path,
    *,
    image_path: Path,
    image_sha256: str,
    overwrite: bool,
) -> None:
    _require_file(path, "model spec")
    if not overwrite:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "reference_source" in raw:
            raise CandidateReferenceError(f"refusing to overwrite model spec provenance: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CandidateReferenceError(f"unable to read model spec: {path}") from exc
    if not isinstance(raw, dict):
        raise CandidateReferenceError("model spec must contain a YAML object")
    raw["reference_source"] = str(image_path)
    raw["reference_source_sha256"] = image_sha256
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    temporary.replace(path)


def build_candidate_reference(
    *,
    sensor_type: str,
    image_path: Path,
    checkpoint_path: Path,
    onnx_path: Path,
    model_spec_path: Path,
    output_dir: Path,
    class_names: Sequence[str],
    model_input_size: int = 640,
    overwrite: bool = False,
    yolo_factory: Callable[[str], object] | None = None,
) -> CandidateReferenceResult:
    """Write matching PyTorch and ONNX references from one explicit R2 image."""

    sensor = _validate_sensor(sensor_type, image_path)
    _require_file(image_path, "image")
    _require_file(checkpoint_path, "checkpoint")
    _require_file(onnx_path, "ONNX model")
    _require_file(model_spec_path, "model spec")
    normalized_classes = tuple(str(name).strip() for name in class_names)
    if not normalized_classes or any(not name for name in normalized_classes):
        raise CandidateReferenceError("class_names must contain non-empty names")
    if len(set(normalized_classes)) != len(normalized_classes):
        raise CandidateReferenceError("class_names must not contain duplicates")

    image = _load_image(image_path)
    reference_input = letterbox_bgr_to_rgb_chw_float32(image, model_input_size)
    model_owner = (yolo_factory or _load_default_yolo)(str(checkpoint_path))
    pytorch_output = _run_pytorch(model_owner, reference_input)
    onnx_output = _run_onnx(onnx_path, reference_input)
    if pytorch_output.shape != onnx_output.shape or pytorch_output.dtype != onnx_output.dtype:
        raise CandidateReferenceError("PyTorch and ONNX outputs differ in shape or dtype")
    if not np.isfinite(reference_input).all() or not np.isfinite(pytorch_output).all() or not np.isfinite(onnx_output).all():
        raise CandidateReferenceError("reference tensors must not contain NaN or Infinity")
    if not np.allclose(pytorch_output, onnx_output, atol=1e-5, rtol=1e-3):
        raise CandidateReferenceError("PyTorch and ONNX outputs differ beyond frozen tolerances")

    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / "reference_input.npy"
    output_path = output_dir / "reference_output.npy"
    metadata_path = output_dir / "reference_metadata.json"
    _write_array(input_path, reference_input, overwrite=overwrite)
    _write_array(output_path, pytorch_output, overwrite=overwrite)
    image_sha256 = _sha256(image_path)
    metadata: dict[str, object] = {
        "schema_version": "1.0",
        "sensor_type": sensor,
        "source_image_path": str(image_path),
        "source_image_sha256": image_sha256,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "onnx_path": str(onnx_path),
        "onnx_sha256": _sha256(onnx_path),
        "model_input_shape": list(reference_input.shape),
        "output_shape": list(pytorch_output.shape),
        "output_dtype": pytorch_output.dtype.name,
        "pytorch_onnx_max_abs_error": float(np.max(np.abs(pytorch_output - onnx_output))),
        "class_names": list(normalized_classes),
        "preprocess": "letterbox_bgr_to_rgb_chw_float32",
    }
    if metadata_path.exists() and not overwrite:
        raise CandidateReferenceError(f"refusing to overwrite existing artifact: {metadata_path}")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _update_model_spec(
        model_spec_path,
        image_path=image_path,
        image_sha256=image_sha256,
        overwrite=overwrite,
    )
    return CandidateReferenceResult(input_path, output_path, metadata_path, metadata)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", required=True, choices=("IR", "SAR"))
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--model-spec", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_candidate_reference(
            sensor_type=args.sensor,
            image_path=args.image,
            checkpoint_path=args.checkpoint,
            onnx_path=args.onnx,
            model_spec_path=args.model_spec,
            output_dir=args.output,
            class_names=_load_class_names(args.classes),
            overwrite=args.overwrite,
        )
    except (CandidateReferenceError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "reference_input": str(result.input_path),
                "reference_output": str(result.output_path),
                "metadata": str(result.metadata_path),
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
