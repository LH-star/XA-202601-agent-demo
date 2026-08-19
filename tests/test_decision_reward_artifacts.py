"""JSONL contract tests for leakage-safe decision reward artifacts."""

from __future__ import annotations

import json

import pytest

from common.contracts import Split
import decision.reward_artifacts as reward_artifacts
from decision.reward_artifacts import (
    CandidateProvenance,
    DecisionRewardArtifactError,
    DecisionRewardRecord,
    read_decision_reward_records,
    validate_decision_reward_records,
    write_decision_reward_records,
)


_SHA256 = "a" * 64
_TRAINING_MANIFEST_SHA256 = "b" * 64


def _provenance(
    model_id: str,
    model_sha256: str = _SHA256,
    *,
    model_version: str = "v1",
    training_manifest_sha256: str = _TRAINING_MANIFEST_SHA256,
) -> CandidateProvenance:
    return CandidateProvenance(
        model_id=model_id,
        model_sha256=model_sha256,
        model_version=model_version,
        training_manifest_sha256=training_manifest_sha256,
    )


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
            "det_ir": _provenance("det_ir_oof_fold_0"),
            "det_sar": _provenance("det_sar_oof_fold_0"),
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
                "det_ir": _provenance("det_ir_full_train"),
                "det_sar": _provenance("det_sar_full_train"),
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
        _provenance("det_ir_oof_fold_0", sha256)


@pytest.mark.parametrize("model_version", ["", "   ", 1])
def test_provenance_requires_non_empty_model_version(model_version: object) -> None:
    with pytest.raises(DecisionRewardArtifactError, match="model_version must be a non-empty string"):
        _provenance("det_ir_oof_fold_0", model_version=model_version)  # type: ignore[arg-type]


def test_provenance_requires_training_manifest_sha256() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="64-character lowercase SHA256"):
        _provenance("det_ir_oof_fold_0", training_manifest_sha256="c" * 63)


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
                "det_ir": _provenance("det_ir_oof_fold_0"),
                "baseline": _provenance("baseline_oof_fold_0"),
            },
        )


def test_nan_is_rejected_before_json_serialization() -> None:
    with pytest.raises(DecisionRewardArtifactError, match=r"finite scores in \[0, 1\]"):
        _record(utilities={"det_ir": float("nan"), "det_sar": 0.4})


@pytest.mark.parametrize("utility", [float("nan"), float("inf"), float("-inf"), -0.01, 1.01])
def test_invalid_utility_range_is_rejected(utility: float) -> None:
    with pytest.raises(DecisionRewardArtifactError, match=r"finite scores in \[0, 1\]"):
        _record(utilities={"det_ir": utility, "det_sar": 0.4})


@pytest.mark.parametrize(
    ("split", "source", "fold_id", "message"),
    [
        (Split.TRAIN, "held_out_validation", "fold_0", "train records must use cross_fitted"),
        (Split.TRAIN, "cross_fitted", None, "cross_fitted train records require a fold_id"),
        (Split.VAL, "cross_fitted", None, "val records must use held_out_validation"),
        (Split.VAL, "held_out_validation", "fold_0", "held_out_validation records must not have a fold_id"),
    ],
)
def test_split_source_and_fold_rules_are_enforced(
    split: Split,
    source: str,
    fold_id: str | None,
    message: str,
) -> None:
    with pytest.raises(DecisionRewardArtifactError, match=message):
        _record(split=split, source=source, fold_id=fold_id)


def test_candidate_provenance_keys_must_be_strings() -> None:
    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance keys must be strings"):
        _record(provenance={"det_ir": _provenance("det_ir_oof_fold_0"), 1: _provenance("det_sar_oof_fold_0")})  # type: ignore[dict-item]


def test_batch_rejects_provenance_drift_within_one_oof_fold() -> None:
    changed = _record(
        frame_id="train-002",
        provenance={
            "det_ir": _provenance("det_ir_oof_fold_0", "c" * 64),
            "det_sar": _provenance("det_sar_oof_fold_0"),
        },
    )

    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance drift"):
        validate_decision_reward_records((_record(), changed))


def test_batch_allows_different_provenance_for_different_oof_folds() -> None:
    fold_one = _record(
        frame_id="train-101",
        fold_id="fold_1",
        provenance={
            "det_ir": _provenance("det_ir_oof_fold_1", "c" * 64),
            "det_sar": _provenance("det_sar_oof_fold_1", "d" * 64),
        },
    )

    assert validate_decision_reward_records((_record(), fold_one)) == (_record(), fold_one)


def test_batch_rejects_provenance_drift_within_held_out_validation() -> None:
    first = _record(
        frame_id="val-001",
        split=Split.VAL,
        source="held_out_validation",
        fold_id=None,
        provenance={
            "det_ir": _provenance("det_ir_full_train"),
            "det_sar": _provenance("det_sar_full_train"),
        },
    )
    changed = _record(
        frame_id="val-002",
        split=Split.VAL,
        source="held_out_validation",
        fold_id=None,
        provenance={
            "det_ir": _provenance("det_ir_full_train", "c" * 64),
            "det_sar": _provenance("det_sar_full_train"),
        },
    )

    with pytest.raises(DecisionRewardArtifactError, match="candidate provenance drift"):
        validate_decision_reward_records((first, changed))


def test_writer_uses_strict_standard_json(monkeypatch, tmp_path) -> None:
    original_dumps = reward_artifacts.json.dumps
    calls: list[dict[str, object]] = []

    def strict_dumps(*args, **kwargs):
        calls.append(kwargs)
        return original_dumps(*args, **kwargs)

    monkeypatch.setattr(reward_artifacts.json, "dumps", strict_dumps)

    write_decision_reward_records(tmp_path / "records.jsonl", (_record(),))

    assert calls
    assert all(call["allow_nan"] is False for call in calls)
