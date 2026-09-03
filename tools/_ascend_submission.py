"""Shared argument handling for Ascend batch submission commands."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.errors import ConfigError


def add_ascend_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sensor", choices=("IR", "SAR", "AUTO"), required=True)
    parser.add_argument("--sensor-model", type=Path, help="verified sensor_v1 .om model; required for --sensor AUTO")
    parser.add_argument("--scene-model", type=Path, required=True, help="verified scene .om model")
    parser.add_argument("--decision-model", type=Path, required=True, help="verified decision .om model")
    parser.add_argument("--det-ir-model", type=Path, required=True, help="verified IR detector .om model")
    parser.add_argument("--det-sar-model", type=Path, required=True, help="verified SAR detector .om model")
    parser.add_argument("--sensor-version", default="sensor_v1@1.0.0")
    parser.add_argument("--det-ir-version", default="det_ir_v1@1.0.0")
    parser.add_argument("--det-sar-version", default="det_sar_v1@1.0.0")
    parser.add_argument("--class-count", type=int, default=4, help="active detector class count")
    parser.add_argument("--device-id", type=int, default=0)


def ascend_pipeline_kwargs(args: argparse.Namespace) -> dict[str, object]:
    if args.sensor == "AUTO" and args.sensor_model is None:
        raise ConfigError("sensor=auto requires --sensor-model")
    result: dict[str, object] = {
        "scene_model": args.scene_model,
        "decision_model": args.decision_model,
        "det_ir_model": args.det_ir_model,
        "det_sar_model": args.det_sar_model,
        "det_ir_version": args.det_ir_version,
        "det_sar_version": args.det_sar_version,
        "class_count": args.class_count,
        "device_id": args.device_id,
    }
    if args.sensor_model is not None:
        result["sensor_model"] = args.sensor_model
        result["sensor_version"] = args.sensor_version
    return result
