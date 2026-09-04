"""Warm end-to-end benchmark helpers for the Ascend formal pipeline."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import numpy as np

from common.contracts import DeploymentBenchmarkResult, SensorType
from common.serialization import to_dict


def _validate_iterations(warmup_runs: int, measured_runs: int) -> None:
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError("warmup_runs must be a non-negative integer")
    if isinstance(measured_runs, bool) or not isinstance(measured_runs, int) or measured_runs <= 0:
        raise ValueError("measured_runs must be a positive integer")


def benchmark_pipeline(
    pipeline: Any,
    *,
    image_input: Any,
    sensor_type: str,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    """Measure existing pipeline calls after warmup, without model reinitialization."""

    _validate_iterations(warmup_runs, measured_runs)
    for _ in range(warmup_runs):
        pipeline.run(image_input)

    results = [pipeline.run(image_input) for _ in range(measured_runs)]
    timings = [result.timing for result in results]
    latencies = np.asarray([timing.total_time_ms for timing in timings], dtype=np.float64)
    if not np.isfinite(latencies).all() or (latencies < 0).any():
        raise ValueError("pipeline timing must contain finite non-negative total_time_ms values")

    first_timing = timings[0]
    average = float(np.mean(latencies))
    result = DeploymentBenchmarkResult(
        benchmark_id=str(uuid4()),
        backend=str(first_timing.backend),
        model_versions=tuple(first_timing.model_versions),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        min_latency_ms=float(np.min(latencies)),
        avg_latency_ms=average,
        p50_latency_ms=float(np.percentile(latencies, 50)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        max_latency_ms=float(np.max(latencies)),
        end_to_end_fps=float(1000.0 / average) if average > 0 else 0.0,
        sensor_type=SensorType(str(sensor_type).upper()),
        warnings=("warm_memory_benchmark_not_competition_fps",),
    )
    return to_dict(result)
