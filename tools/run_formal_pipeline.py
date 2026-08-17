"""Run one IR/SAR frame through the locally verified formal Contracts v1 assembly."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.errors import AgentError
from common.serialization import dumps_json
from pipeline.formal import build_formal_pipeline, load_formal_image_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local formal Contracts v1 pipeline for one frame.")
    parser.add_argument("--image", type=Path, required=True, help="input IR or SAR image")
    parser.add_argument(
        "--sensor",
        choices=("IR", "SAR", "UNKNOWN"),
        required=True,
        help="trusted sensor metadata; scene is always inferred from pixels",
    )
    parser.add_argument("--registry", type=Path, help="optional model registry path")
    parser.add_argument("--device", default="cpu", help="PyTorch device for formal adapters")
    parser.add_argument(
        "--runtime",
        choices=("pytorch", "hybrid_onnx"),
        default="pytorch",
        help="formal runtime: all PyTorch, or ONNX scene/decision with PyTorch detectors",
    )
    parser.add_argument("--output-json", type=Path, help="optional output JSON path")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline_builder: Callable[..., object] = build_formal_pipeline,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        item = load_formal_image_input(args.image, args.sensor)
        builder_args = {"registry_path": args.registry, "device": args.device}
        if args.runtime != "pytorch":
            builder_args["runtime"] = args.runtime
        pipeline = pipeline_builder(**builder_args)
        result = pipeline.run(item)
        payload = dumps_json(result, indent=2)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(payload + "\n", encoding="utf-8")
    except (AgentError, OSError, ValueError) as exc:
        print(dumps_json({"ok": False, "error": str(exc)}))
        return 2
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
