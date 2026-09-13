"""Benchmark Ascend full image-decode through official-result-file execution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.errors import AgentError
from common.serialization import dumps_json
from deployment.acceptance import build_acceptance_manifest
from deployment.submission import benchmark_submission
from pipeline.ascend_formal import build_ascend_pipeline
from tools._ascend_submission import add_ascend_model_arguments, ascend_pipeline_kwargs, prepare_acceptance_context


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="directory of representative images")
    parser.add_argument("--output-dir", type=Path, required=True, help="dedicated benchmark result directory")
    parser.add_argument("--warmup", type=int, default=10, help="full decode-to-write warmup runs excluded from metrics")
    parser.add_argument(
        "--warmup-routes",
        action="store_true",
        help="run each requested detector route once before the benchmark warmup; no labels are written during route warmup",
    )
    parser.add_argument("--repeat", type=int, default=30, help="full decode-to-write measured frames")
    parser.add_argument("--output-json", type=Path, required=True, help="full-path benchmark evidence JSON")
    add_ascend_model_arguments(parser)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    pipeline_builder: Callable[..., Any] = build_ascend_pipeline,
    runner: Callable[..., dict[str, Any]] = benchmark_submission,
) -> int:
    args = build_parser().parse_args(argv)
    pipeline: Any | None = None
    try:
        acceptance = prepare_acceptance_context(args)
        pipeline = pipeline_builder(**ascend_pipeline_kwargs(args))
        payload = runner(
            pipeline,
            input_root=args.input_dir,
            output_root=args.output_dir,
            sensor_type=args.sensor,
            class_count=args.class_count,
            warmup_runs=args.warmup,
            measured_runs=args.repeat,
            warmup_routes=args.warmup_routes,
        )
        if acceptance is not None:
            profile, state, runtime = acceptance
            payload["acceptance"] = build_acceptance_manifest(
                profile,
                state,
                runtime,
                input_root=args.input_dir,
                output_root=args.output_dir,
                measured_runs=int(payload["processed_frames"]),
                input_image_count=int(payload["input_image_count"]),
                submission_set=args.submission_set,
            )
            payload["competition_fps_eligibility_reason"] = (
                "identity_bound_full_input_pass"
                if payload.get("competition_fps_eligible")
                else "full_input_pass_required"
            )
        else:
            # A direct benchmark is useful during development, but its model and
            # runtime identity are not frozen for competition evidence.
            payload["competition_fps_eligible"] = False
            payload["competition_fps_eligibility_reason"] = "acceptance_profile_required"
        encoded = dumps_json(payload, indent=2)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    except (AgentError, OSError, ValueError) as exc:
        print(dumps_json({"ok": False, "error": str(exc)}))
        return 2
    finally:
        close = getattr(pipeline, "close", None)
        if callable(close):
            close()
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
