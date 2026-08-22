"""CLI preflight for development-only scene candidate experiments."""

from __future__ import annotations

import argparse
import json

from scene_understanding.candidate_experiments import run_development_candidates, write_candidate_dry_run_report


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
    parser.add_argument("--config", default="scene_understanding/configs/scene_v1.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Required until the real candidate trainer is explicitly implemented.",
    )
    parser.add_argument("--run", action="store_true", help="Run the six development-only training jobs.")
    args = parser.parse_args()
    if args.dry_run == args.run: parser.error("pass exactly one of --dry-run or --run")
    if args.dry_run:
        report = write_candidate_dry_run_report(
            split_manifest_path=args.split_manifest,
            output_path=args.output,
            fold_count=args.fold_count,
            seed=args.seed,
        )
    else:
        report = run_development_candidates(
            config_path=args.config,
            split_manifest_path=args.split_manifest,
            output_path=args.output,
            fold_count=args.fold_count,
            seed=args.seed,
            epochs=args.epochs,
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
