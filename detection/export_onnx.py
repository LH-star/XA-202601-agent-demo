"""CLI for a model-owner ONNX export with the frozen detector input shape."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from detection.experiment import DetectionExperimentError, export_detector_onnx, load_experiment_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a formal detector to ONNX")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = export_detector_onnx(
            load_experiment_config(args.config),
            weight_path=args.weights,
            overwrite=args.overwrite_artifacts,
        )
    except (DetectionExperimentError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "onnx_path": str(result.onnx_path),
                "model_spec_path": str(result.spec_path),
                "reference_input_path": str(result.reference_input_path),
                "reference_output_path": str(result.reference_output_path),
                "input_size": list(result.input_size),
                "opset": result.opset,
            },
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
