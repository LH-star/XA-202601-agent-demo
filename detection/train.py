"""CLI for one reproducible formal detector training run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from detection.experiment import DetectionExperimentError, load_experiment_config, train_detector


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train an IR or SAR formal YOLO detector")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = train_detector(
            load_experiment_config(args.config), overwrite=args.overwrite_artifacts
        )
    except (DetectionExperimentError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "weight_path": str(result.weight_path), "metrics_path": str(result.metrics_path), "report": result.report}, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
