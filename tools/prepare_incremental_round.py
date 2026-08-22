"""CLI for preparing the official R2 incremental Round 1 data locally."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.errors import AgentError
from incremental.official_round import OfficialRoundError, prepare_official_incremental_round


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare official incremental_round_1 data")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts") / "incremental_round_1")
    args = parser.parse_args(argv)
    try:
        summary = prepare_official_incremental_round(args.source, args.output)
    except (AgentError, OfficialRoundError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, **summary}, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
