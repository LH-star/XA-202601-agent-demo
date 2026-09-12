"""Tests for R2-only incremental candidate ranking."""

from __future__ import annotations

import pytest


def _config() -> dict[str, object]:
    return {
        "schema_version": "xa_incremental_candidate_selection_v1",
        "round": "incremental_round_1",
        "data_version": "datasets_r2_inc_train",
        "selection_split": "val",
        "new_map50_tie_tolerance": 0.005,
        "sensors": ["IR", "SAR"],
    }


def _candidate(
    candidate_id: str,
    sensor: str,
    *,
    new_map50: float,
    old_proxy_map50: float,
    latency_ms: float,
) -> dict[str, object]:
    return {
        "candidate_id": candidate_id,
        "sensor_type": sensor,
        "data_version": "datasets_r2_inc_train",
        "selection_stage": "incremental_round_1",
        "selection_split": "val",
        "new_class_map50": new_map50,
        "old_class_proxy_map50": old_proxy_map50,
        "teacher_drift": 0.02,
        "update_latency_ms": latency_ms,
        "saturation_passed": True,
    }


def test_selection_prioritizes_r2_new_class_map50_then_old_proxy_then_latency() -> None:
    from incremental.candidate_selection import select_incremental_candidates

    report = select_incremental_candidates(
        _config(),
        [
            _candidate("ir_c0", "IR", new_map50=0.51, old_proxy_map50=0.80, latency_ms=9.0),
            _candidate("ir_c1", "IR", new_map50=0.54, old_proxy_map50=0.60, latency_ms=12.0),
            _candidate("ir_c2", "IR", new_map50=0.54, old_proxy_map50=0.60, latency_ms=8.0),
            _candidate("sar_c0", "SAR", new_map50=0.49, old_proxy_map50=0.70, latency_ms=10.0),
            _candidate("sar_c1", "SAR", new_map50=0.49, old_proxy_map50=0.76, latency_ms=15.0),
        ],
    )

    assert report["official_metrics_required"] is True
    assert report["selected"]["IR"]["candidate_id"] == "ir_c2"
    assert report["selected"]["SAR"]["candidate_id"] == "sar_c1"
    assert report["selection_evidence"] == {
        "data_version": "datasets_r2_inc_train",
        "selection_stage": "incremental_round_1",
        "selection_split": "val",
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("selection_split", "test", "selection_split"),
        ("selection_stage", "base_test", "selection_stage"),
        ("data_version", "base_split_v1", "data_version"),
    ],
)
def test_selection_rejects_metrics_outside_declared_r2_validation_scope(
    field: str, value: str, message: str
) -> None:
    from incremental.candidate_selection import CandidateSelectionError, select_incremental_candidates

    candidate = _candidate("ir_c0", "IR", new_map50=0.5, old_proxy_map50=0.7, latency_ms=9.0)
    candidate[field] = value

    with pytest.raises(CandidateSelectionError, match=message):
        select_incremental_candidates(_config(), [candidate, _candidate("sar_c0", "SAR", new_map50=0.5, old_proxy_map50=0.7, latency_ms=9.0)])


def test_selection_rejects_saturated_candidate_even_when_its_score_is_higher() -> None:
    from incremental.candidate_selection import CandidateSelectionError, select_incremental_candidates

    saturated = _candidate("ir_bad", "IR", new_map50=0.9, old_proxy_map50=0.9, latency_ms=1.0)
    saturated["saturation_passed"] = False

    with pytest.raises(CandidateSelectionError, match="saturation"):
        select_incremental_candidates(
            _config(),
            [saturated, _candidate("sar_c0", "SAR", new_map50=0.5, old_proxy_map50=0.7, latency_ms=9.0)],
        )
