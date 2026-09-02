"""Print a read-only Ascend board environment inventory as JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from deployment.ascend.environment import ProbeExecutionError, collect_environment


def _dumps(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def main(
    argv: list[str] | None = None,
    *,
    collector: Callable[..., dict[str, object]] = collect_environment,
) -> int:
    parser = argparse.ArgumentParser(description="Audit an Ascend board environment without changing it.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python-executable", default="python3.10")
    args = parser.parse_args(argv)

    try:
        payload = collector(python_executable=args.python_executable)
    except ProbeExecutionError as exc:
        print(_dumps({"ok": False, "error": str(exc)}), end="")
        return 2

    encoded = _dumps(payload)
    if args.output is not None:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
