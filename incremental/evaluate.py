"""Offline incremental evaluation CLI.

Usage (proxy phase — direct values)::

    python -m incremental.evaluate \\
      --base-model-version det_ir_v1 \\
      --candidate-model-version det_ir_inc_proxy_v1_r1 \\
      --stage incremental_round_1 \\
      --old-map-before 0.72 \\
      --old-map-after 0.69 \\
      --new-map 0.45 \\
      --update-time-ms 123456.0 \\
      --method kd_lwf \\
      --promotion-threshold 0.85
      # promoted if all thresholds are met; else rejected

Usage (proxy phase — read training metadata)::

    python -m incremental.evaluate \\
      --from-training-dir artifacts/models/incremental/proxy_round_1/ \\
      --old-map-before 0.72 \\
      --old-map-after 0.69 \\
      --new-map 0.45 \\
      --stage incremental_round_1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common.serialization import dumps_json
from incremental.evaluator import IncrementalEvaluatorImpl, build_evaluation_result


def _load_training_metadata(train_dir: Path) -> dict:
    """Load metadata JSON from a training output directory."""
    meta_path = train_dir / "training_metadata.json"
    if not meta_path.is_file():
        raise SystemExit(f"Training metadata not found: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Offline incremental evaluation",
    )
    # --- Evaluation inputs ---
    parser.add_argument("--base-model-version", default=None)
    parser.add_argument("--candidate-model-version", default=None)
    parser.add_argument("--stage", default="incremental_round_1")
    parser.add_argument("--old-map-before", type=float, default=None)
    parser.add_argument("--old-map-after", type=float, default=None)
    parser.add_argument("--new-map", type=float, default=None)
    parser.add_argument("--update-time-ms", type=float, default=None)
    parser.add_argument("--method", default="kd_lwf")

    # --- Promotion ---
    parser.add_argument(
        "--promotion-threshold",
        type=float,
        default=0.85,
        help="Minimum KRR for auto-promotion (default: 0.85)",
    )
    parser.add_argument(
        "--new-map-threshold",
        type=float,
        default=0.0,
        help="Minimum New-mAP50 for auto-promotion (default: 0.0)",
    )
    parser.add_argument("--promoted", action="store_true", default=False)
    parser.add_argument("--rejection-reason", default=None)

    # --- Metadata ---
    parser.add_argument("--evaluation-id", default=None)
    parser.add_argument("--from-training-dir", type=Path, default=None)

    # --- Output ---
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true", default=False)

    args = parser.parse_args(argv)

    # --- Resolve from training metadata ------------------------------------
    if args.from_training_dir:
        train_dir = args.from_training_dir.resolve()
        meta = _load_training_metadata(train_dir)
        if args.base_model_version is None:
            args.base_model_version = meta.get("base_model_version", "")
        if args.candidate_model_version is None:
            args.candidate_model_version = meta.get("candidate_model_version", "")
        if args.update_time_ms is None:
            args.update_time_ms = float(meta.get("training_time_ms", 0.0))
        if args.method == "kd_lwf":
            args.method = meta.get("method", args.method)
        print(f"Loaded training metadata from {train_dir}")
        print(f"  Base version    : {args.base_model_version}")
        print(f"  Candidate version: {args.candidate_model_version}")
        print(f"  Training time   : {args.update_time_ms:.0f} ms")

    # --- Validate required inputs ------------------------------------------
    if args.old_map_before is None:
        raise SystemExit("--old-map-before is required")
    if args.old_map_after is None:
        raise SystemExit("--old-map-after is required")
    if args.new_map is None:
        raise SystemExit("--new-map is required")
    if args.update_time_ms is None:
        args.update_time_ms = 0.0

    # --- Auto-promotion logic ----------------------------------------------
    try:
        result_no_promotion = build_evaluation_result(
            evaluation_id=args.evaluation_id or "eval_tmp",
            stage=args.stage,
            base_model_version=args.base_model_version or "unknown",
            candidate_model_version=args.candidate_model_version or "unknown",
            method=args.method,
            old_map_before=args.old_map_before,
            old_map_after=args.old_map_after,
            new_map=args.new_map,
            update_time_ms=float(args.update_time_ms),
            promoted=True,  # Temporary to compute KRR
        )
        computed_krr = result_no_promotion.krr
    except Exception as exc:
        print(f"Error computing KRR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    # Determine promotion
    if not args.promoted and args.rejection_reason is None:
        # Auto-decide
        if computed_krr >= args.promotion_threshold and args.new_map >= args.new_map_threshold:
            args.promoted = True
            print(
                f"✅ AUTO-PROMOTED: KRR={computed_krr:.4f} ≥ "
                f"threshold={args.promotion_threshold}, "
                f"New-mAP50={args.new_map:.4f} ≥ {args.new_map_threshold}"
            )
        else:
            args.promoted = False
            reasons = []
            if computed_krr < args.promotion_threshold:
                reasons.append("krr_below_threshold")
            if args.new_map < args.new_map_threshold:
                reasons.append("new_map_below_threshold")
            args.rejection_reason = "_and_".join(reasons) or "krr_below_threshold"
            print(
                f"❌ REJECTED: {args.rejection_reason} "
                f"(KRR={computed_krr:.4f}, New-mAP50={args.new_map:.4f})"
            )

    # --- Build final result ------------------------------------------------
    try:
        result = build_evaluation_result(
            evaluation_id=args.evaluation_id
            or f"eval_{args.stage}_{args.candidate_model_version or 'unknown'}",
            stage=args.stage,
            base_model_version=args.base_model_version or "unknown",
            candidate_model_version=args.candidate_model_version or "unknown",
            method=args.method,
            old_map_before=args.old_map_before,
            old_map_after=args.old_map_after,
            new_map=args.new_map,
            update_time_ms=float(args.update_time_ms),
            promoted=args.promoted,
            rejection_reason=args.rejection_reason if not args.promoted else None,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    # --- Output ------------------------------------------------------------
    output_str = dumps_json(result)

    if args.output:
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_str, encoding="utf-8")
        print(f"Evaluation result saved to {output_path}")

    if args.json:
        print(output_str)
    else:
        print()
        print("=" * 60)
        print("Evaluation Result")
        print("=" * 60)
        print(f"  Evaluation ID      : {result.evaluation_id}")
        print(f"  Stage              : {result.stage}")
        print(f"  Method             : {result.method}")
        print(f"  Base model         : {result.base_model_version}")
        print(f"  Candidate model    : {result.candidate_model_version}")
        print(f"  Old mAP50 before   : {result.old_map_before:.4f}")
        print(f"  Old mAP50 after    : {result.old_map_after:.4f}")
        print(f"  KRR                : {result.krr:.6f}")
        print(f"  New-mAP50          : {result.new_map:.4f}")
        print(f"  Update time (ms)   : {result.update_time_ms:.0f}")
        print(f"  Promoted           : {result.promoted}")
        if result.rejection_reason:
            print(f"  Rejection reason   : {result.rejection_reason}")
        print("=" * 60)
        if "proxy" in (result.candidate_model_version or "").lower():
            print(
                "⚠️  PROXY EXPERIMENT — do NOT register as official "
                "New-mAP50/KRR."
            )
        print()


if __name__ == "__main__":
    main()
