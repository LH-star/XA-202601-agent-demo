"""Select an R2-only incremental detector candidate from GPU validation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from incremental.candidate_selection import (
    CandidateSelectionError,
    load_candidate_metrics,
    load_selection_config,
    select_incremental_candidates,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.output.exists() and not args.overwrite:
            raise CandidateSelectionError(f"output already exists: {args.output}; pass --overwrite to replace it")
        config = load_selection_config(args.config)
        report = select_incremental_candidates(config, load_candidate_metrics(args.metrics))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except CandidateSelectionError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps({"ok": True, "output": args.output.as_posix(), "status": report["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
