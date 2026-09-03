"""Measure warm end-to-end latency of a verified Ascend 310B4 formal pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.errors import AgentError
from common.serialization import dumps_json
from deployment.ascend.pipeline_benchmark import benchmark_pipeline
from pipeline.ascend_formal import build_ascend_pipeline, load_ascend_image_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="input IR or SAR image")
    parser.add_argument("--sensor", choices=("IR", "SAR", "AUTO"), required=True)
    parser.add_argument("--sensor-model", type=Path, help="verified sensor_v1 .om model; required for --sensor AUTO")
    parser.add_argument(
        "--sensor-version",
        default="sensor_v1@1.0.0",
        help="explicit sensor resolver identity recorded in benchmark evidence",
    )
    parser.add_argument("--scene-model", type=Path, required=True, help="verified scene .om model")
    parser.add_argument("--decision-model", type=Path, required=True, help="verified decision .om model")
    parser.add_argument("--det-ir-model", type=Path, required=True, help="verified IR detector .om model")
    parser.add_argument("--det-sar-model", type=Path, required=True, help="verified SAR detector .om model")
    parser.add_argument(
        "--det-ir-version",
        default="det_ir_v1@1.0.0",
        help="explicit IR detector model identity recorded in benchmark evidence",
    )
    parser.add_argument(
        "--det-sar-version",
        default="det_sar_v1@1.0.0",
        help="explicit SAR detector model identity recorded in benchmark evidence",
    )
    parser.add_argument("--class-count", type=int, default=4, help="detector class count; base models use 4")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10, help="discarded warmup runs")
    parser.add_argument("--repeat", type=int, default=30, help="measured runs after warmup")
    parser.add_argument("--output-json", type=Path, required=True, help="benchmark evidence JSON")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline_builder: Callable[..., Any] = build_ascend_pipeline,
    benchmarker: Callable[..., dict[str, Any]] = benchmark_pipeline,
) -> int:
    args = build_parser().parse_args(argv)
    if args.sensor == "AUTO" and args.sensor_model is None:
        print(dumps_json({"ok": False, "error": "sensor=auto requires --sensor-model"}))
        return 2
    pipeline: Any | None = None
    try:
        item = load_ascend_image_input(args.image, args.sensor)
        builder_args: dict[str, Any] = dict(
            scene_model=args.scene_model,
            decision_model=args.decision_model,
            det_ir_model=args.det_ir_model,
            det_sar_model=args.det_sar_model,
            det_ir_version=args.det_ir_version,
            det_sar_version=args.det_sar_version,
            class_count=args.class_count,
            device_id=args.device_id,
        )
        if args.sensor_model is not None:
            builder_args["sensor_model"] = args.sensor_model
            builder_args["sensor_version"] = args.sensor_version
        pipeline = pipeline_builder(**builder_args)
        payload = benchmarker(
            pipeline,
            image_input=item,
            sensor_type="UNKNOWN" if args.sensor == "AUTO" else args.sensor,
            warmup_runs=args.warmup,
            measured_runs=args.repeat,
        )
        encoded = dumps_json(payload, indent=2)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    except (AgentError, OSError, ValueError) as exc:
        print(dumps_json({"ok": False, "error": str(exc)}))
        return 2
    finally:
        close = getattr(pipeline, "close", None)
        if callable(close):
            close()
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
