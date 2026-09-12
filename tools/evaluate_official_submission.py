"""Validate three official prediction sets and call the organizer-supplied evaluator unchanged."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.serialization import dumps_json
from deployment.official_evaluation import OfficialEvaluationError, evaluate_official_submission


DEFAULT_NAMES = "soldier,small_aircraft,warship,tank,patrol_boat,armored_vehicle"


def _csv(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("value must contain at least one comma-separated item")
    return values


def _class_ids(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("class IDs must be comma-separated integers") from exc
    if not values or len(values) != len(set(values)) or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("class IDs must be non-empty, unique, non-negative integers")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-script", type=Path, required=True)
    parser.add_argument("--expected-script-sha256")
    parser.add_argument("--base-gt", type=Path, required=True)
    parser.add_argument("--old-base-pred", type=Path, required=True)
    parser.add_argument("--new-base-pred", type=Path, required=True)
    parser.add_argument("--incremental-gt", type=Path, required=True)
    parser.add_argument("--new-incremental-pred", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--names", type=_csv, default=_csv(DEFAULT_NAMES))
    parser.add_argument("--old-classes", type=_class_ids, default=(0, 1, 2, 3))
    parser.add_argument("--new-classes", type=_class_ids, default=(4, 5))
    parser.add_argument("--fps", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = evaluate_official_submission(
            official_script=args.official_script,
            expected_script_sha256=args.expected_script_sha256,
            base_gt_dir=args.base_gt,
            old_base_predictions=args.old_base_pred,
            new_base_predictions=args.new_base_pred,
            incremental_gt_dir=args.incremental_gt,
            new_incremental_predictions=args.new_incremental_pred,
            names=args.names,
            old_classes=args.old_classes,
            new_classes=args.new_classes,
            fps=args.fps,
        )
    except (OfficialEvaluationError, OSError, ValueError) as exc:
        print(dumps_json({"ok": False, "error": str(exc)}))
        return 2
    encoded = dumps_json(payload, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
