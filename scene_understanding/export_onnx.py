"""Export a trained scene classifier to an ONNX handoff artifact."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a scene model to ONNX.")
    parser.add_argument("--model-dir", required=True, help="Directory containing model.pth")
    parser.add_argument("--output", required=True, help="Output .onnx path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Opt in to dynamic batch; static batch one is the deployment default.",
    )
    args = parser.parse_args()
    result = export_scene_onnx(
        Path(args.model_dir) / "model.pth",
        args.output,
        dynamic_batch=args.dynamic_batch,
        opset_version=args.opset,
    )
    print(result)


if __name__ == "__main__":
    main()
