"""Leakage-safe offline evidence tests for future decision-policy promotion."""

from __future__ import annotations

import pytest

from common.contracts import Split
from decision.reward_evidence import (
    DecisionRewardEvidence,
    EvidenceSource,
    evaluate_decision_promotion,
)


def _evidence(
    frame_id: str,
    split: Split,
    source: EvidenceSource,
    utilities: dict[str, float],
) -> DecisionRewardEvidence:
    return DecisionRewardEvidence(
        frame_id=frame_id,
        split=split,
        source=source,
        candidate_utilities=utilities,
    )


def test_promotion_uses_validation_mean_and_records_partition_counts() -> None:
    report = evaluate_decision_promotion(
        train_evidence=(
            _evidence(
                "train-1",
                Split.TRAIN,
                EvidenceSource.CROSS_FITTED,
                {"det_ir": 0.8, "det_sar": 0.1},
            ),
            _evidence(
                "train-2",
                Split.TRAIN,
                EvidenceSource.CROSS_FITTED,
                {"det_ir": 0.2, "det_sar": 0.7},
            ),
        ),
        validation_evidence=(
            _evidence(
                "val-1",
                Split.VAL,
                EvidenceSource.HELD_OUT_VALIDATION,
                {"det_ir": 0.8, "det_sar": 0.3},
            ),
            _evidence(
                "val-2",
                Split.VAL,
                EvidenceSource.HELD_OUT_VALIDATION,
                {"det_ir": 0.6, "det_sar": 0.5},
            ),
        ),
    )

    assert report.selected_candidate_id == "det_ir"
    assert dict(report.validation_mean_utilities) == {"det_ir": 0.7, "det_sar": 0.4}
    assert report.train_examples == 2
    assert report.validation_examples == 2


def test_test_split_is_rejected_before_promotion() -> None:
    with pytest.raises(ValueError, match="only train and val"):
        _evidence(
            "test-1",
            Split.TEST,
            EvidenceSource.CROSS_FITTED,
            {"det_ir": 0.5, "det_sar": 0.5},
        )


def test_train_requires_cross_fitted_provenance() -> None:
    with pytest.raises(ValueError, match="train evidence must use cross_fitted"):
        _evidence(
            "train-1",
            Split.TRAIN,
            EvidenceSource.HELD_OUT_VALIDATION,
            {"det_ir": 0.5, "det_sar": 0.5},
        )


def test_validation_requires_held_out_validation_provenance() -> None:
    with pytest.raises(ValueError, match="val evidence must use held_out_validation"):
        _evidence(
            "val-1",
            Split.VAL,
            EvidenceSource.CROSS_FITTED,
            {"det_ir": 0.5, "det_sar": 0.5},
        )


def test_equal_validation_means_choose_lexicographically_first_candidate() -> None:
    train = _evidence(
        "train-1",
        Split.TRAIN,
        EvidenceSource.CROSS_FITTED,
        {"det_sar": 0.5, "det_ir": 0.5},
    )
    validation = _evidence(
        "val-1",
        Split.VAL,
        EvidenceSource.HELD_OUT_VALIDATION,
        {"det_sar": 0.5, "det_ir": 0.5},
    )

    report = evaluate_decision_promotion(
        train_evidence=(train,),
        validation_evidence=(validation,),
    )

    assert report.selected_candidate_id == "det_ir"


def test_promotion_rejects_duplicate_frame_ids() -> None:
    train = _evidence(
        "train-1",
        Split.TRAIN,
        EvidenceSource.CROSS_FITTED,
        {"det_ir": 0.5, "det_sar": 0.4},
    )
    duplicate = _evidence(
        "train-1",
        Split.TRAIN,
        EvidenceSource.CROSS_FITTED,
        {"det_ir": 0.6, "det_sar": 0.4},
    )
    validation = _evidence(
        "val-1",
        Split.VAL,
        EvidenceSource.HELD_OUT_VALIDATION,
        {"det_ir": 0.5, "det_sar": 0.4},
    )

    with pytest.raises(ValueError, match="duplicate frame_id"):
        evaluate_decision_promotion(
            train_evidence=(train, duplicate),
            validation_evidence=(validation,),
        )


def test_promotion_rejects_candidate_set_drift() -> None:
    train = _evidence(
        "train-1",
        Split.TRAIN,
        EvidenceSource.CROSS_FITTED,
        {"det_ir": 0.5, "det_sar": 0.4},
    )
    validation = _evidence(
        "val-1",
        Split.VAL,
        EvidenceSource.HELD_OUT_VALIDATION,
        {"det_ir": 0.5, "det_sar": 0.4},
    )
    drifted = _evidence(
        "val-2",
        Split.VAL,
        EvidenceSource.HELD_OUT_VALIDATION,
        {"det_ir": 0.5, "baseline": 0.4},
    )

    with pytest.raises(ValueError, match="candidate sets must match"):
        evaluate_decision_promotion(
            train_evidence=(train,),
            validation_evidence=(validation, drifted),
        )
