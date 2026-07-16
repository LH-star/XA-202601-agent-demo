"""Run the Contracts v1 reference pipeline for one IR or SAR image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.errors import AgentError
from common.serialization import dumps_json
from pipeline.controller import build_v1_demo_pipeline, load_v1_image_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="XA-202601 Contracts v1 single-frame pipeline")
    parser.add_argument("--image", type=Path, required=True, help="input IR or SAR image")
    parser.add_argument("--class-count", type=int, default=4, help="number of detector classes")
    parser.add_argument("--output-json", type=Path, help="optional output JSON path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        item = load_v1_image_input(args.image)
        result = build_v1_demo_pipeline(args.class_count).run(item)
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
