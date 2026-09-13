"""Run one frozen static-OM tensor parity check on an Ascend board."""

from __future__ import annotations

import argparse
import json

from deployment.ascend.parity import check_model_parity, check_yolo_semantic_parity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tensor", "yolo-semantic"), default="tensor")
    parser.add_argument("--model", help="Path to the .om model (required for tensor mode)")
    parser.add_argument("--input", help="Frozen .npy input tensor (required for tensor mode)")
    parser.add_argument("--expected", help="Frozen CPU/PyTorch .npy output tensor")
    parser.add_argument("--actual", help="Observed OM .npy output tensor (required for yolo-semantic mode)")
    parser.add_argument("--output", required=True, help="JSON evidence output path")
    parser.add_argument("--actual-output", help="Optional .npy path for the observed OM output")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--input-width", type=int, default=640)
    parser.add_argument("--input-height", type=int, default=512)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--nms-threshold", type=float, default=0.45)
    parser.add_argument("--class-count", type=int, default=4, help="YOLO class count for semantic mode")
    parser.add_argument("--min-iou", type=float, default=0.95)
    parser.add_argument("--max-score-delta", type=float, default=0.01)
    parser.add_argument("--max-coordinate-delta-px", type=float, default=0.25)
    args = parser.parse_args(argv)
    try:
        if args.mode == "tensor":
            if not args.model or not args.input or not args.expected:
                raise ValueError("tensor mode requires --model, --input, and --expected")
            report = check_model_parity(
                model_path=args.model,
                input_path=args.input,
                expected_path=args.expected,
                output_path=args.output,
                actual_output_path=args.actual_output,
                atol=args.atol,
                rtol=args.rtol,
                device_id=args.device_id,
            )
        else:
            if not args.expected or not args.actual:
                raise ValueError("yolo-semantic mode requires --expected and --actual")
            report = check_yolo_semantic_parity(
                expected_path=args.expected,
                actual_path=args.actual,
                output_path=args.output,
                input_size=(args.input_width, args.input_height),
                conf_threshold=args.conf_threshold,
                nms_threshold=args.nms_threshold,
                class_count=args.class_count,
                min_iou=args.min_iou,
                max_score_delta=args.max_score_delta,
                max_coordinate_delta_px=args.max_coordinate_delta_px,
            )
    except (FileNotFoundError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
