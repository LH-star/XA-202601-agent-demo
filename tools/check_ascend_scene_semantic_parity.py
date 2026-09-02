"""Run the fixed scene parity bundle through one Ascend OM model."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from deployment.ascend.runtime import AscendModelSession
from deployment.ascend.scene_parity import evaluate_scene_semantic_parity


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_scene_semantic_parity(
    *,
    model_path: str | Path,
    bundle_path: str | Path,
    output_path: str | Path,
    strict_atol: float = 1e-5,
    strict_rtol: float = 1e-3,
    max_probability_delta: float = 0.01,
    session_factory: Callable[[Path], Any] = AscendModelSession,
) -> dict[str, Any]:
    """Run every fixed bundle input once and persist an auditable JSON report."""

    model = Path(model_path)
    bundle = Path(bundle_path)
    output = Path(output_path)
    if not model.is_file():
        raise FileNotFoundError(f"Ascend OM model does not exist: {model}")
    if not bundle.is_file():
        raise FileNotFoundError(f"scene parity bundle does not exist: {bundle}")
    with session_factory(model) as session:
        report = evaluate_scene_semantic_parity(
            bundle,
            run=lambda value: session.run(value)[0],
            strict_atol=strict_atol,
            strict_rtol=strict_rtol,
            max_probability_delta=max_probability_delta,
        )
    report["model_path"] = str(model)
    report["model_sha256"] = _sha256(model)
    report["bundle_path"] = str(bundle)
    report["bundle_sha256"] = _sha256(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a static scene_v1 .om model")
    parser.add_argument("--bundle", required=True, help="Path to scene_semantic_parity_bundle.npz")
    parser.add_argument("--output", required=True, help="Path to the JSON evidence report")
    parser.add_argument("--strict-atol", type=float, default=1e-5)
    parser.add_argument("--strict-rtol", type=float, default=1e-3)
    parser.add_argument("--max-probability-delta", type=float, default=0.01)
    args = parser.parse_args()
    report = check_scene_semantic_parity(
        model_path=args.model,
        bundle_path=args.bundle,
        output_path=args.output,
        strict_atol=args.strict_atol,
        strict_rtol=args.strict_rtol,
        max_probability_delta=args.max_probability_delta,
    )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["acceptance_status"] in {"PASS", "PASS_WITH_WARNING"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
