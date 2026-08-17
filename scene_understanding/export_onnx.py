"""Export scene models to ONNX, including the formal handoff contract."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from scene_understanding.experiment import (
    REPOSITORY_ROOT,
    SceneExperimentConfig,
    SceneExperimentError,
    _sha256,
    load_scene_config,
    scene_provenance,
)
from scene_understanding.model import build_scene_model, load_scene_weights


def export_scene_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    dynamic_batch: bool = False,
    opset_version: int = 17,
) -> Path:
    """Export a static batch-one model unless a caller explicitly requests dynamic batch."""
    checkpoint = Path(checkpoint_path)
    output = Path(output_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Scene checkpoint does not exist: {checkpoint}")
    output.parent.mkdir(parents=True, exist_ok=True)

    model = build_scene_model(num_classes=4, input_channels=1)
    model.load_state_dict(load_scene_weights(checkpoint, device="cpu"))
    model.eval()
    dynamic_axes = (
        {"input": {0: "batch"}, "output": {0: "batch"}}
        if dynamic_batch
        else None
    )
    sample = torch.zeros((1, 1, 224, 224), dtype=torch.float32)
    torch.onnx.export(
        model,
        sample,
        str(output),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )
    return output


def _portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def export_formal_scene_onnx(
    config: SceneExperimentConfig,
    *,
    overwrite: bool = False,
) -> Path:
    """Export and cross-check the formal model against a PyTorch reference tensor."""
    if not config.weight_path.is_file():
        raise SceneExperimentError(f"formal scene weight does not exist: {config.weight_path}")
    outputs = (
        config.onnx_path,
        config.model_spec_path,
        config.reference_input_path,
        config.reference_output_path,
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise SceneExperimentError(f"formal scene ONNX artifact already exists: {existing[0]}")

    config.output_root.mkdir(parents=True, exist_ok=True)
    model = build_scene_model(num_classes=len(config.classes), input_channels=1)
    model.load_state_dict(load_scene_weights(config.weight_path, device="cpu"))
    model.eval()
    reference_input = np.linspace(
        -1.0,
        1.0,
        num=1 * 1 * config.input_size[0] * config.input_size[1],
        dtype=np.float32,
    ).reshape((1, 1, *config.input_size))
    with torch.inference_mode():
        pytorch_output = model(torch.from_numpy(reference_input)).detach().cpu().numpy()
    torch.onnx.export(
        model,
        torch.from_numpy(reference_input),
        str(config.onnx_path),
        export_params=True,
        opset_version=config.onnx_opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(config.onnx_path), providers=["CPUExecutionProvider"])
        onnx_output = np.asarray(session.run(["output"], {"input": reference_input})[0])
    except Exception as exc:
        raise SceneExperimentError(f"ONNX Runtime scene reference inference failed: {exc}") from exc
    if pytorch_output.shape != onnx_output.shape or pytorch_output.dtype != onnx_output.dtype:
        raise SceneExperimentError("PyTorch and ONNX scene outputs differ in shape or dtype")
    if not np.isfinite(reference_input).all() or not np.isfinite(pytorch_output).all() or not np.isfinite(onnx_output).all():
        raise SceneExperimentError("formal scene ONNX tensors must be finite")
    atol = 1e-5
    rtol = 1e-3
    if not np.allclose(pytorch_output, onnx_output, atol=atol, rtol=rtol):
        raise SceneExperimentError("PyTorch and ONNX scene outputs differ beyond frozen tolerances")
    np.save(config.reference_input_path, reference_input, allow_pickle=False)
    np.save(config.reference_output_path, pytorch_output, allow_pickle=False)
    spec = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "role": "scene",
        "backend": "onnxruntime_cpu_validated",
        "artifact_path": _portable_path(config.onnx_path),
        "sha256": _sha256(config.onnx_path),
        "pytorch_weight_sha256": _sha256(config.weight_path),
        "provenance": scene_provenance(config),
        "opset_version": config.onnx_opset,
        "inputs": [{"name": "input", "shape": [1, 1, *config.input_size], "dtype": "float32"}],
        "outputs": [{"name": "output", "shape": [1, len(config.classes)], "dtype": "float32"}],
        "runtime_check": {
            "enabled": True,
            "reference_backend": "pytorch",
            "input": _portable_path(config.reference_input_path),
            "output": _portable_path(config.reference_output_path),
            "atol": atol,
            "rtol": rtol,
        },
        "preprocess": {
            "color": "grayscale",
            "resize": list(config.input_size),
            "tensor_layout": "NCHW",
            "dtype": "float32",
            "scale": "divide_by_255_then_normalize_mean_0.5_std_0.5",
        },
        "postprocess": {"type": "argmax_softmax", "classes": list(config.classes)},
    }
    config.model_spec_path.write_text(
        yaml.safe_dump(spec, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    return config.onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the frozen formal scene model to ONNX.")
    parser.add_argument(
        "--config",
        default="scene_understanding/configs/scene_v1.yaml",
        help="Formal scene configuration path.",
    )
    parser.add_argument(
        "--overwrite-artifacts",
        action="store_true",
        help="Explicitly replace canonical ONNX handoff artifacts.",
    )
    args = parser.parse_args()
    print(export_formal_scene_onnx(
        load_scene_config(args.config),
        overwrite=args.overwrite_artifacts,
    ))


if __name__ == "__main__":
    main()
