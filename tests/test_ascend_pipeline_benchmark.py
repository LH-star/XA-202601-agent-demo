from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pytest
from jsonschema import validate

from deployment.ascend.pipeline_benchmark import benchmark_pipeline


@dataclass(frozen=True)
class _Timing:
    total_time_ms: float
    backend: str = "ascend310b4_acl"
    model_versions: tuple[str, ...] = ("scene_v1@1.0.0", "det_ir_v1@1.0.0")


@dataclass(frozen=True)
class _Result:
    timing: _Timing


class _RecordingPipeline:
    def __init__(self, latencies_ms: list[float]) -> None:
        self._latencies_ms = iter(latencies_ms)
        self.call_count = 0

    def run(self, image_input: object) -> _Result:
        self.call_count += 1
        return _Result(_Timing(next(self._latencies_ms)))


def test_benchmark_excludes_warmup_and_reports_percentiles() -> None:
    pipeline = _RecordingPipeline([100.0, 100.0, 10.0, 20.0, 30.0])

    result = benchmark_pipeline(
        pipeline,
        image_input=object(),
        sensor_type="IR",
        warmup_runs=2,
        measured_runs=3,
    )

    assert pipeline.call_count == 5
    assert result["sensor_type"] == "IR"
    assert result["warmup_runs"] == 2
    assert result["measured_runs"] == 3
    assert result["min_latency_ms"] == 10.0
    assert result["avg_latency_ms"] == 20.0
    assert result["p50_latency_ms"] == 20.0
    assert result["p95_latency_ms"] == 29.0
    assert result["max_latency_ms"] == 30.0
    assert result["end_to_end_fps"] == 50.0
    assert result["backend"] == "ascend310b4_acl"
    assert result["warnings"] == ["warm_memory_benchmark_not_competition_fps"]


@pytest.mark.parametrize(
    ("warmup_runs", "measured_runs", "message"),
    [(-1, 1, "warmup_runs"), (0, 0, "measured_runs")],
)
def test_benchmark_rejects_invalid_iteration_counts(
    warmup_runs: int, measured_runs: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        benchmark_pipeline(
            _RecordingPipeline([1.0]),
            image_input=object(),
            sensor_type="SAR",
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )


def test_benchmark_report_matches_deployment_benchmark_schema() -> None:
    result = benchmark_pipeline(
        _RecordingPipeline([1.0, 2.0]),
        image_input=object(),
        sensor_type="SAR",
        warmup_runs=0,
        measured_runs=2,
    )
    schema_path = Path(__file__).parents[1] / "schemas" / "deployment_benchmark_result.schema.json"

    validate(result, json.loads(schema_path.read_text(encoding="utf-8")))
