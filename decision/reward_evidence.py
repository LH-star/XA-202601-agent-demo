"""Leakage-safe offline evidence for future learned decision policies.

The online decision interface never receives reward labels.  This module is
only for validating offline detector evidence before it is used to train or
select a later decision-policy candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import re
from types import MappingProxyType
from typing import Mapping, Sequence

from common.contracts import Split


_CANDIDATE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class EvidenceSource(str, Enum):
    """Provenance that makes an offline reward record eligible for its split."""

    CROSS_FITTED = "cross_fitted"
    HELD_OUT_VALIDATION = "held_out_validation"


class DecisionRewardError(ValueError):
    """Raised when reward evidence would violate decision-policy isolation."""


@dataclass(frozen=True, slots=True)
class DecisionRewardEvidence:
    """Utilities for all policy candidates on one offline frame.

    A train record is eligible only if each detector prediction was generated
    out of fold.  A validation record is eligible only if it came from the
    held-out validation set.  The final test split is intentionally rejected.
    """

    frame_id: str
    split: Split
    source: EvidenceSource
    candidate_utilities: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise DecisionRewardError("frame_id must be a non-empty string")
        if self.split not in (Split.TRAIN, Split.VAL):
            raise DecisionRewardError("decision reward evidence only train and val splits")
        if not isinstance(self.source, EvidenceSource):
            raise DecisionRewardError("source must be an EvidenceSource")
        if self.split is Split.TRAIN and self.source is not EvidenceSource.CROSS_FITTED:
            raise DecisionRewardError("train evidence must use cross_fitted provenance")
        if self.split is Split.VAL and self.source is not EvidenceSource.HELD_OUT_VALIDATION:
            raise DecisionRewardError("val evidence must use held_out_validation provenance")
        if not isinstance(self.candidate_utilities, Mapping):
            raise DecisionRewardError("candidate_utilities must be a mapping")

        normalized: dict[str, float] = {}
        for candidate_id, utility in self.candidate_utilities.items():
            if not isinstance(candidate_id, str) or not _CANDIDATE_ID_RE.fullmatch(candidate_id):
                raise DecisionRewardError("candidate IDs must use non-empty snake_case")
            if isinstance(utility, bool) or not isinstance(utility, (int, float)):
                raise DecisionRewardError("candidate utilities must be finite scores in [0, 1]")
            numeric = float(utility)
            if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
                raise DecisionRewardError("candidate utilities must be finite scores in [0, 1]")
            normalized[candidate_id] = numeric
        if len(normalized) < 2:
            raise DecisionRewardError("at least two candidate utilities are required")

        object.__setattr__(
            self,
            "candidate_utilities",
            MappingProxyType(dict(sorted(normalized.items()))),
        )


@dataclass(frozen=True, slots=True)
class DecisionPromotionReport:
    """Deterministic validation-only summary for a candidate policy set."""

    selected_candidate_id: str
    validation_mean_utilities: Mapping[str, float]
    train_examples: int
    validation_examples: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "validation_mean_utilities",
            MappingProxyType(dict(sorted(self.validation_mean_utilities.items()))),
        )


def _validate_partition(
    evidence: Sequence[DecisionRewardEvidence],
    split: Split,
) -> tuple[str, ...]:
    if not evidence:
        raise DecisionRewardError(f"{split.value} evidence must not be empty")
    if any(not isinstance(record, DecisionRewardEvidence) for record in evidence):
        raise DecisionRewardError("evidence must contain DecisionRewardEvidence records")
    if any(record.split is not split for record in evidence):
        raise DecisionRewardError(f"{split.value} evidence contains another split")

    frame_ids = tuple(record.frame_id for record in evidence)
    if len(frame_ids) != len(set(frame_ids)):
        raise DecisionRewardError(f"duplicate frame_id in {split.value} evidence")

    candidate_ids = tuple(evidence[0].candidate_utilities)
    if any(tuple(record.candidate_utilities) != candidate_ids for record in evidence[1:]):
        raise DecisionRewardError("candidate sets must match")
    return candidate_ids


def evaluate_decision_promotion(
    *,
    train_evidence: Sequence[DecisionRewardEvidence],
    validation_evidence: Sequence[DecisionRewardEvidence],
) -> DecisionPromotionReport:
    """Select a candidate only from held-out validation utilities.

    This is an offline gate, not a model trainer and not a frozen-test
    evaluator.  Candidate ties use their stable identifier as a deterministic
    secondary key.
    """

    candidate_ids = _validate_partition(train_evidence, Split.TRAIN)
    if _validate_partition(validation_evidence, Split.VAL) != candidate_ids:
        raise DecisionRewardError("candidate sets must match")

    train_ids = {record.frame_id for record in train_evidence}
    validation_ids = {record.frame_id for record in validation_evidence}
    if train_ids & validation_ids:
        raise DecisionRewardError("frame_id must not appear in both train and val evidence")

    validation_mean_utilities = {
        candidate_id: sum(
            record.candidate_utilities[candidate_id] for record in validation_evidence
        )
        / len(validation_evidence)
        for candidate_id in candidate_ids
    }
    selected_candidate_id = min(
        candidate_ids,
        key=lambda candidate_id: (-validation_mean_utilities[candidate_id], candidate_id),
    )
    return DecisionPromotionReport(
        selected_candidate_id=selected_candidate_id,
        validation_mean_utilities=validation_mean_utilities,
        train_examples=len(train_evidence),
        validation_examples=len(validation_evidence),
    )
