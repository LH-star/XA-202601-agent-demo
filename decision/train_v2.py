"""CLI for the candidate-only decision v2 reward-policy trainer."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from decision.v2_experiment import load_decision_v2_config, train_decision_v2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the candidate decision v2 routing policy.")
    parser.add_argument(
        "--config",
        default="decision/configs/decision_v2.yaml",
        help="Candidate decision-v2 YAML configuration.",
    )
    parser.add_argument("--evidence", required=True, help="Validated decision_reward_v2 JSONL path.")
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args(argv)
    report = train_decision_v2(
        load_decision_v2_config(args.config),
        args.evidence,
        overwrite_artifacts=args.overwrite_artifacts,
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
