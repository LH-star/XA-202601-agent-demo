"""CLI for one frozen-test detector evaluation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from detection.experiment import DetectionExperimentError, evaluate_detector, load_experiment_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an IR or SAR detector on its fixed test split")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = evaluate_detector(
            load_experiment_config(args.config),
            weight_path=args.weights,
            overwrite=args.overwrite_artifacts,
        )
    except (DetectionExperimentError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "metrics_path": str(report)}, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
