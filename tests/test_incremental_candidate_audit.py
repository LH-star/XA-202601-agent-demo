"""Tests for R2-only incremental candidate audit helpers."""

from __future__ import annotations

import pytest


def test_validation_summary_uses_only_observed_old_classes_and_both_new_classes() -> None:
    from incremental.candidate_audit import summarize_validation_map50

    summary = summarize_validation_map50(
        {2: 0.995, 3: 0.645, 4: 0.977, 5: 0.920},
        observed_class_ids={2, 3, 4, 5},
    )

    assert summary["old_class_proxy_map50"] == pytest.approx(0.82)
    assert summary["new_class_map50"] == pytest.approx(0.9485)
    assert summary["unobserved_old_class_ids"] == [0, 1]


def test_validation_summary_rejects_missing_new_class_metric() -> None:
    from incremental.candidate_audit import CandidateAuditError, summarize_validation_map50

    with pytest.raises(CandidateAuditError, match="new classes"):
        summarize_validation_map50(
            {2: 0.9, 3: 0.8, 4: 0.7},
            observed_class_ids={2, 3, 4, 5},
        )


def test_old_class_prediction_drift_penalizes_unmatched_old_prediction() -> None:
    from incremental.candidate_audit import old_class_prediction_drift

    teacher = [
        (2, 0.9, (0.0, 0.0, 10.0, 10.0)),
    ]
    candidate = [
        (2, 0.8, (0.0, 0.0, 10.0, 10.0)),
        (3, 0.7, (20.0, 20.0, 30.0, 30.0)),
    ]

    assert old_class_prediction_drift(teacher, candidate) == pytest.approx(0.525)


def test_saturation_summary_requires_nonempty_predictions_and_no_max_det_hit() -> None:
    from incremental.candidate_audit import CandidateAuditError, summarize_saturation

    assert summarize_saturation([3, 5, 2], max_det=300) == {
        "images_scanned": 3,
        "prediction_boxes_total": 10,
        "prediction_boxes_max": 5,
        "empty_images": 0,
        "saturated_images": 0,
        "status": "passed",
    }
    with pytest.raises(CandidateAuditError, match="saturated"):
        summarize_saturation([300], max_det=300)


def test_audit_report_uses_formal_output_policy_for_the_hard_saturation_gate() -> None:
    from incremental.candidate_audit import build_audit_report

    report = build_audit_report(
        candidate_id="sar_c0_50",
        sensor_type="SAR",
        metadata={"data_version": "datasets_r2_inc_train", "training_time_ms": 96961.1},
        class_map50={2: 0.995, 3: 0.173, 4: 0.995, 5: 0.925},
        observed_class_ids={2, 3, 4, 5},
        teacher_drift=0.12,
        prediction_counts=[4, 7, 3],
        max_det=300,
        saturation_policy={"confidence": 0.25, "iou": 0.45},
        low_threshold_diagnostic={
            "confidence": 0.001,
            "iou": 0.7,
            "candidate_saturated_images": 40,
        },
    )

    assert report["saturation"]["status"] == "passed"
    assert report["saturation"]["policy"] == {"confidence": 0.25, "iou": 0.45, "max_det": 300}
    assert report["low_threshold_diagnostic"]["candidate_saturated_images"] == 40
    assert report["selection_metric"]["saturation_passed"] is True


def test_metric_record_requires_r2_metadata_and_preserves_validation_scope() -> None:
    from incremental.candidate_audit import build_selection_metric

    record = build_selection_metric(
        candidate_id="ir_c0_50",
        sensor_type="IR",
        metadata={"data_version": "datasets_r2_inc_train", "training_time_ms": 182511.25},
        validation_summary={"old_class_proxy_map50": 0.82, "new_class_map50": 0.9485},
        teacher_drift=0.123,
        saturation={"status": "passed"},
    )

    assert record == {
        "candidate_id": "ir_c0_50",
        "sensor_type": "IR",
        "data_version": "datasets_r2_inc_train",
        "selection_stage": "incremental_round_1",
        "selection_split": "val",
        "new_class_map50": 0.9485,
        "old_class_proxy_map50": 0.82,
        "teacher_drift": 0.123,
        "update_latency_ms": 182511.25,
        "saturation_passed": True,
    }


def test_parse_r2_audit_data_requires_frozen_incremental_validation_scope() -> None:
    from incremental.candidate_audit import parse_r2_audit_data

    parsed = parse_r2_audit_data(
        {
            "source_is_official_incremental_round": True,
            "sensor_type": "IR",
            "stage_filter": ["incremental_round_1"],
            "old_class_ids": [0, 1, 2, 3],
            "new_class_ids": [4, 5],
            "train": "R2/train.txt",
            "val": "R2/val.txt",
            "validation_split": {
                "strategy": "stratified_holdout_v1",
                "fraction": 0.2,
                "seed": 20260705,
                "train_images": 80,
                "val_images": 20,
                "train_list_sha256": "a" * 64,
                "val_list_sha256": "b" * 64,
            },
        },
        expected_sensor="IR",
    )

    assert parsed["train"] == "R2/train.txt"
    assert parsed["val"] == "R2/val.txt"


def test_parse_r2_audit_data_rejects_test_scope() -> None:
    from incremental.candidate_audit import CandidateAuditError, parse_r2_audit_data

    with pytest.raises(CandidateAuditError, match="stage_filter"):
        parse_r2_audit_data(
            {
                "source_is_official_incremental_round": True,
                "sensor_type": "SAR",
                "stage_filter": ["test"],
                "old_class_ids": [0, 1, 2, 3],
                "new_class_ids": [4, 5],
                "train": "R2/train.txt",
                "val": "R2/val.txt",
                "validation_split": {
                    "strategy": "stratified_holdout_v1",
                    "fraction": 0.2,
                    "seed": 20260705,
                },
            },
            expected_sensor="SAR",
        )


def test_build_audit_report_keeps_selection_metric_and_diagnostics_together() -> None:
    from incremental.candidate_audit import build_audit_report

    report = build_audit_report(
        candidate_id="sar_c0_50",
        sensor_type="SAR",
        metadata={"data_version": "datasets_r2_inc_train", "training_time_ms": 96961.1},
        class_map50={2: 0.995, 3: 0.173, 4: 0.995, 5: 0.925},
        observed_class_ids={2, 3, 4, 5},
        teacher_drift=0.12,
        prediction_counts=[4, 7, 3],
        max_det=300,
        saturation_policy={"confidence": 0.25, "iou": 0.45},
        low_threshold_diagnostic={"candidate_saturated_images": 0},
    )

    assert report["selection_metric"]["new_class_map50"] == pytest.approx(0.96)
    assert report["selection_metric"]["old_class_proxy_map50"] == pytest.approx(0.584)
    assert report["saturation"]["status"] == "passed"
    assert report["validation"]["class_map50"] == {"2": 0.995, "3": 0.173, "4": 0.995, "5": 0.925}
