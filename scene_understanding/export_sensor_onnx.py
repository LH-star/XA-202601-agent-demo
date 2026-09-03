"""Export sensor_v1 to static ONNX with a PyTorch and ONNX Runtime parity check."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from scene_understanding.experiment import REPOSITORY_ROOT, _sha256
from scene_understanding.model import load_scene_weights
from scene_understanding.sensor_experiment import (
    SensorExperimentConfig,
    SensorExperimentError,
    load_sensor_config,
    sensor_provenance,
)
from scene_understanding.sensor_model import build_sensor_model


def _portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def export_formal_sensor_onnx(config: SensorExperimentConfig, *, overwrite: bool = False) -> Path:
    """Export exactly one grayscale binary classifier for CPU/Ascend handoff."""
    if not config.weight_path.is_file():
        raise SensorExperimentError(f"formal sensor weight does not exist: {config.weight_path}")
    outputs = (config.onnx_path, config.model_spec_path, config.reference_input_path, config.reference_output_path)
    if any(path.exists() for path in outputs) and not overwrite:
        raise SensorExperimentError("formal sensor ONNX artifact already exists")
    config.output_root.mkdir(parents=True, exist_ok=True)
    model = build_sensor_model()
    model.load_state_dict(load_scene_weights(config.weight_path, device="cpu"))
    model.eval()
    reference_input = np.linspace(-1.0, 1.0, num=1 * 1 * 224 * 224, dtype=np.float32).reshape((1, 1, 224, 224))
    with torch.inference_mode():
        pytorch_output = model(torch.from_numpy(reference_input)).detach().cpu().numpy()
    torch.onnx.export(model, torch.from_numpy(reference_input), str(config.onnx_path), export_params=True, opset_version=config.onnx_opset, do_constant_folding=True, input_names=["input"], output_names=["output"], dynamic_axes=None)
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(config.onnx_path), providers=["CPUExecutionProvider"])
        onnx_output = np.asarray(session.run(["output"], {"input": reference_input})[0])
    except Exception as exc:
        raise SensorExperimentError(f"ONNX Runtime sensor reference inference failed: {exc}") from exc
    if pytorch_output.shape != (1, 2) or onnx_output.shape != (1, 2) or not np.isfinite(pytorch_output).all() or not np.isfinite(onnx_output).all():
        raise SensorExperimentError("formal sensor ONNX tensors must be finite binary logits")
    if not np.allclose(pytorch_output, onnx_output, atol=1e-5, rtol=1e-3):
        raise SensorExperimentError("PyTorch and ONNX sensor outputs differ beyond frozen tolerances")
    np.save(config.reference_input_path, reference_input, allow_pickle=False)
    np.save(config.reference_output_path, pytorch_output, allow_pickle=False)
    spec = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "role": "sensor_resolution",
        "backend": "onnxruntime_cpu_validated",
        "artifact_path": _portable_path(config.onnx_path),
        "sha256": _sha256(config.onnx_path),
        "pytorch_weight_sha256": _sha256(config.weight_path),
        "provenance": sensor_provenance(config),
        "opset_version": config.onnx_opset,
        "inputs": [{"name": "input", "shape": [1, 1, 224, 224], "dtype": "float32"}],
        "outputs": [{"name": "output", "shape": [1, 2], "dtype": "float32"}],
        "runtime_check": {"enabled": True, "reference_backend": "pytorch", "input": _portable_path(config.reference_input_path), "output": _portable_path(config.reference_output_path), "atol": 1e-5, "rtol": 1e-3},
        "preprocess": {"color": "grayscale", "resize": [224, 224], "tensor_layout": "NCHW", "dtype": "float32", "scale": "divide_by_255_then_normalize_mean_0.5_std_0.5"},
        "postprocess": {"type": "argmax_softmax", "classes": list(config.classes)},
    }
    config.model_spec_path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=False), encoding="utf-8")
    return config.onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="scene_understanding/configs/sensor_v1.yaml")
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args()
    print(export_formal_sensor_onnx(load_sensor_config(args.config), overwrite=args.overwrite_artifacts))


if __name__ == "__main__":
    main()
