"""CLI preflight for development-only scene candidate experiments."""

from __future__ import annotations

import argparse
import json

from scene_understanding.candidate_experiments import write_candidate_dry_run_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plan scene candidate experiments without consuming fixed test data."
    )
    parser.add_argument("--split-manifest", default="docs/base_split_manifest.csv")
    parser.add_argument(
        "--output", default="artifacts/runs/scene_candidates/development_cv_plan.json"
    )
    parser.add_argument("--fold-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Required until the real candidate trainer is explicitly implemented.",
    )
    args = parser.parse_args()
    if not args.dry_run:
        parser.error("real training is not available yet; pass --dry-run")
    report = write_candidate_dry_run_report(
        split_manifest_path=args.split_manifest,
        output_path=args.output,
        fold_count=args.fold_count,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
