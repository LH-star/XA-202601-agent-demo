"""Export the frozen decision policy to ONNX with a CPU runtime cross-check."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from decision.experiment import (
    REPOSITORY_ROOT,
    DecisionExperimentConfig,
    DecisionExperimentError,
    load_decision_config,
)
from decision.model import DecisionPolicyNetwork
from decision.train import _decision_provenance


@dataclass(frozen=True, slots=True)
class DecisionOnnxExportResult:
    """Paths and tolerance result from a successful formal ONNX export."""

    onnx_path: Path
    model_spec_path: Path
    reference_input_path: Path
    reference_output_path: Path
    max_abs_diff: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _load_policy(config: DecisionExperimentConfig) -> DecisionPolicyNetwork:
    model = DecisionPolicyNetwork(hidden_size=config.hidden_size)
    try:
        state_dict = torch.load(config.weight_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DecisionExperimentError(f"cannot load formal decision weight: {config.weight_path}") from exc
    if not isinstance(state_dict, dict):
        raise DecisionExperimentError("formal decision checkpoint must be a state_dict mapping")
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise DecisionExperimentError("formal decision checkpoint does not match decision_v1") from exc
    model.eval()
    return model


def export_formal_decision_onnx(
    config: DecisionExperimentConfig,
    *,
    overwrite: bool = False,
) -> DecisionOnnxExportResult:
    """Export static decision_v1 ONNX and prove it agrees with PyTorch on a fixed vector."""
    if not config.weight_path.is_file():
        raise DecisionExperimentError(f"formal decision weight does not exist: {config.weight_path}")
    outputs = (
        config.onnx_path,
        config.model_spec_path,
        config.reference_input_path,
        config.reference_output_path,
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise DecisionExperimentError(f"formal decision ONNX artifact already exists: {existing[0]}")

    config.output_root.mkdir(parents=True, exist_ok=True)
    model = _load_policy(config)
    reference_input = np.linspace(-1.0, 1.0, num=config.feature_dim, dtype=np.float32).reshape(
        1,
        config.feature_dim,
    )
    with torch.inference_mode():
        pytorch_output = model(torch.from_numpy(reference_input)).detach().cpu().numpy()
    torch.onnx.export(
        model,
        torch.from_numpy(reference_input),
        str(config.onnx_path),
        export_params=True,
        opset_version=config.onnx_opset,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes=None,
    )
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(config.onnx_path), providers=["CPUExecutionProvider"])
        onnx_output = np.asarray(session.run(["logits"], {"features": reference_input})[0])
    except Exception as exc:
        raise DecisionExperimentError(f"ONNX Runtime decision reference inference failed: {exc}") from exc
    if pytorch_output.shape != onnx_output.shape or pytorch_output.dtype != onnx_output.dtype:
        raise DecisionExperimentError("PyTorch and ONNX decision outputs differ in shape or dtype")
    if not (
        np.isfinite(reference_input).all()
        and np.isfinite(pytorch_output).all()
        and np.isfinite(onnx_output).all()
    ):
        raise DecisionExperimentError("formal decision ONNX tensors must be finite")
    atol = 1e-5
    rtol = 1e-3
    if not np.allclose(pytorch_output, onnx_output, atol=atol, rtol=rtol):
        raise DecisionExperimentError("PyTorch and ONNX decision outputs differ beyond frozen tolerances")

    np.save(config.reference_input_path, reference_input, allow_pickle=False)
    np.save(config.reference_output_path, pytorch_output, allow_pickle=False)
    spec = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "role": "decision",
        "backend": "onnxruntime_cpu_validated",
        "artifact_path": _portable_path(config.onnx_path),
        "sha256": _sha256(config.onnx_path),
        "pytorch_weight_sha256": _sha256(config.weight_path),
        "provenance": _decision_provenance(config),
        "opset_version": config.onnx_opset,
        "inputs": [{"name": "features", "shape": [1, config.feature_dim], "dtype": "float32"}],
        "outputs": [
            {"name": "logits", "shape": [1, len(config.detector_classes)], "dtype": "float32"}
        ],
        "runtime_check": {
            "enabled": True,
            "reference_backend": "pytorch",
            "input": _portable_path(config.reference_input_path),
            "output": _portable_path(config.reference_output_path),
            "atol": atol,
            "rtol": rtol,
        },
        "preprocess": {
            "source": "SceneResult_and_QualityResult",
            "feature_order": [
                "scene_air",
                "scene_sea",
                "scene_urban",
                "scene_forest",
                "sensor_ir",
                "sensor_sar",
                "sensor_unknown",
                "blur_score",
                "contrast_score",
                "noise_score",
                "brightness_score",
            ],
            "tensor_layout": "NC",
            "dtype": "float32",
        },
        "postprocess": {"type": "argmax", "classes": list(config.detector_classes)},
    }
    config.model_spec_path.write_text(
        yaml.safe_dump(spec, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    return DecisionOnnxExportResult(
        onnx_path=config.onnx_path,
        model_spec_path=config.model_spec_path,
        reference_input_path=config.reference_input_path,
        reference_output_path=config.reference_output_path,
        max_abs_diff=float(np.max(np.abs(pytorch_output - onnx_output))),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the frozen formal decision model to ONNX.")
    parser.add_argument(
        "--config",
        default="decision/configs/decision_v1.yaml",
        help="Formal decision configuration path.",
    )
    parser.add_argument(
        "--overwrite-artifacts",
        action="store_true",
        help="Explicitly replace canonical ONNX handoff artifacts.",
    )
    args = parser.parse_args()
    result = export_formal_decision_onnx(
        load_decision_config(args.config),
        overwrite=args.overwrite_artifacts,
    )
    print(result.onnx_path)


if __name__ == "__main__":
    main()
