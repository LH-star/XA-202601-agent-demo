"""JSONL contract tests for leakage-safe decision reward artifacts."""

from __future__ import annotations

import json

import pytest

from common.contracts import Split
from decision.reward_artifacts import (
    CandidateProvenance,
    DecisionRewardArtifactError,
    DecisionRewardRecord,
    read_decision_reward_records,
    validate_decision_reward_records,
    write_decision_reward_records,
)


_SHA256 = "a" * 64


def _record(
    *,
    frame_id: str = "train-001",
    split: Split = Split.TRAIN,
    source: str = "cross_fitted",
    fold_id: str | None = "fold_0",
    utilities: dict[str, float] | None = None,
    provenance: dict[str, CandidateProvenance] | None = None,
) -> DecisionRewardRecord:
    return DecisionRewardRecord(
        frame_id=frame_id,
        split=split,
        source=source,
        fold_id=fold_id,
        candidate_utilities=utilities or {"det_ir": 0.75, "det_sar": 0.5},
        candidate_provenance=provenance
        or {
            "det_ir": CandidateProvenance("det_ir_oof_fold_0", _SHA256),
            "det_sar": CandidateProvenance("det_sar_oof_fold_0", _SHA256),
        },
    )


def test_jsonl_round_trip_accepts_valid_train_and_validation_records(tmp_path) -> None:
    records = (
        _record(),
        _record(
            frame_id="val-001",
            split=Split.VAL,
            source="held_out_validation",
            fold_id=None,
            provenance={
                "det_ir": CandidateProvenance("det_ir_full_train", _SHA256),
                "det_sar": CandidateProvenance("det_sar_full_train", _SHA256),
            },
        ),
    )
    output = tmp_path / "reward_evidence.jsonl"

    write_decision_reward_records(output, records)

    assert read_decision_reward_records(output) == records
    assert validate_decision_reward_records(records) == records
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[0]) == records[0].to_dict()


def test_test_split_is_rejected() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="only train and val"):
        _record(split=Split.TEST)


@pytest.mark.parametrize("sha256", ["A" * 64, "a" * 63, "not-a-sha"])
def test_invalid_provenance_sha256_is_rejected(sha256: str) -> None:
    with pytest.raises(DecisionRewardArtifactError, match="64-character lowercase SHA256"):
        CandidateProvenance("det_ir_oof_fold_0", sha256)


@pytest.mark.parametrize(
    "utilities",
    [
        {"det_ir": 0.5},
        {"det_ir": 0.5, "det_sar": 0.4, "baseline": 0.2},
    ],
)
def test_candidate_set_must_be_exactly_ir_and_sar(utilities: dict[str, float]) -> None:
    with pytest.raises(DecisionRewardArtifactError, match="exactly det_ir and det_sar"):
        _record(utilities=utilities)


def test_candidate_utility_keys_must_be_strings() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="candidate utility keys must be strings"):
        _record(utilities={"det_ir": 0.5, 1: 0.4})  # type: ignore[dict-item]


def test_batch_rejects_duplicate_frame_ids() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="duplicate frame_id"):
        validate_decision_reward_records((_record(), _record()))


def test_candidate_provenance_must_match_the_exact_candidate_set() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance must contain exactly det_ir and det_sar"):
        _record(
            provenance={
                "det_ir": CandidateProvenance("det_ir_oof_fold_0", _SHA256),
                "baseline": CandidateProvenance("baseline_oof_fold_0", _SHA256),
            },
        )


def test_nan_is_rejected_before_json_serialization() -> None:
    with pytest.raises(DecisionRewardArtifactError, match=r"finite scores in \[0, 1\]"):
        _record(utilities={"det_ir": float("nan"), "det_sar": 0.4})
