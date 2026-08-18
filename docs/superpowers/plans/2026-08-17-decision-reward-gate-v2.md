# Decision Reward Gate v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Add an offline validation gate that only permits leakage-safe detector reward evidence to supervise or select a future decision policy.

**Architecture:** A new decision.reward_evidence module owns immutable reward records and promotion validation. It accepts only cross-fitted train evidence and held-out validation evidence, while labels, detections, rewards, and provenance remain outside DecisionEngine and the online Pipeline.

**Tech Stack:** Python 3.11, dataclasses, common.contracts.Split, pytest.

---

## File Map

- Create: decision/reward_evidence.py - evidence types and deterministic promotion summary.
- Create: tests/test_decision_reward_evidence.py - behavior-first leak-prevention tests.
- Modify: decision/README.md - a current-status bullet and verification command.
- Modify: decision/__init__.py - preserve RuleBasedPlanner and export stable offline types.

### Task 1: Write the Failing Contract Tests

**Files:**
- Create: tests/test_decision_reward_evidence.py

- [x] **Step 1: Write a valid promotion test**

~~~python
from common.contracts import Split
from decision.reward_evidence import (
    DecisionRewardEvidence,
    EvidenceSource,
    evaluate_decision_promotion,
)


def make_evidence(frame_id, split, source, utilities):
    return DecisionRewardEvidence(
        frame_id=frame_id,
        split=split,
        source=source,
        candidate_utilities=utilities,
    )


def test_promotion_uses_validation_mean_and_records_partition_counts():
    report = evaluate_decision_promotion(
        train_evidence=(
            make_evidence("train-1", Split.TRAIN, EvidenceSource.CROSS_FITTED, {"det_ir": 0.8, "det_sar": 0.1}),
            make_evidence("train-2", Split.TRAIN, EvidenceSource.CROSS_FITTED, {"det_ir": 0.2, "det_sar": 0.7}),
        ),
        validation_evidence=(
            make_evidence("val-1", Split.VAL, EvidenceSource.HELD_OUT_VALIDATION, {"det_ir": 0.8, "det_sar": 0.3}),
            make_evidence("val-2", Split.VAL, EvidenceSource.HELD_OUT_VALIDATION, {"det_ir": 0.6, "det_sar": 0.5}),
        ),
    )

    assert report.selected_candidate_id == "det_ir"
    assert report.validation_mean_utilities == {"det_ir": 0.7, "det_sar": 0.4}
    assert report.train_examples == 2
    assert report.validation_examples == 2
~~~

- [x] **Step 2: Add rejection and deterministic-tie tests**

~~~python
import pytest


def test_test_split_is_rejected_before_promotion():
    with pytest.raises(ValueError, match="only train and val"):
        make_evidence("test-1", Split.TEST, EvidenceSource.CROSS_FITTED, {"det_ir": 0.5, "det_sar": 0.5})


def test_train_requires_cross_fitted_provenance():
    with pytest.raises(ValueError, match="train evidence must use cross_fitted"):
        make_evidence("train-1", Split.TRAIN, EvidenceSource.HELD_OUT_VALIDATION, {"det_ir": 0.5, "det_sar": 0.5})


def test_validation_requires_held_out_validation_provenance():
    with pytest.raises(ValueError, match="val evidence must use held_out_validation"):
        make_evidence("val-1", Split.VAL, EvidenceSource.CROSS_FITTED, {"det_ir": 0.5, "det_sar": 0.5})


def test_equal_validation_means_choose_lexicographically_first_candidate():
    train = make_evidence("train-1", Split.TRAIN, EvidenceSource.CROSS_FITTED, {"det_sar": 0.5, "det_ir": 0.5})
    validation = make_evidence("val-1", Split.VAL, EvidenceSource.HELD_OUT_VALIDATION, {"det_sar": 0.5, "det_ir": 0.5})

    assert evaluate_decision_promotion(
        train_evidence=(train,), validation_evidence=(validation,)
    ).selected_candidate_id == "det_ir"


def test_promotion_rejects_duplicate_frame_ids_and_candidate_set_drift():
    train = make_evidence("train-1", Split.TRAIN, EvidenceSource.CROSS_FITTED, {"det_ir": 0.5, "det_sar": 0.4})
    duplicate = make_evidence("train-1", Split.TRAIN, EvidenceSource.CROSS_FITTED, {"det_ir": 0.6, "det_sar": 0.4})
    validation = make_evidence("val-1", Split.VAL, EvidenceSource.HELD_OUT_VALIDATION, {"det_ir": 0.5, "det_sar": 0.4})
    drifted = make_evidence("val-2", Split.VAL, EvidenceSource.HELD_OUT_VALIDATION, {"det_ir": 0.5, "baseline": 0.4})

    with pytest.raises(ValueError, match="duplicate frame_id"):
        evaluate_decision_promotion(train_evidence=(train, duplicate), validation_evidence=(validation,))
    with pytest.raises(ValueError, match="candidate sets must match"):
        evaluate_decision_promotion(train_evidence=(train,), validation_evidence=(validation, drifted))
~~~

- [x] **Step 3: Verify the test is red**

Run:

~~~powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_decision_reward_evidence.py
~~~

Expected: import failure for the absent decision.reward_evidence module.

- [x] **Step 4: Commit the red test**

~~~powershell
git add tests/test_decision_reward_evidence.py
git commit -m "test: define decision reward evidence gate"
~~~

### Task 2: Implement the Gate

**Files:**
- Create: decision/reward_evidence.py
- Modify: decision/__init__.py
- Test: tests/test_decision_reward_evidence.py

- [x] **Step 1: Create the full reward-evidence module**

~~~python
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import re
from types import MappingProxyType
from typing import Mapping

from common.contracts import Split


_CANDIDATE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class EvidenceSource(str, Enum):
    CROSS_FITTED = "cross_fitted"
    HELD_OUT_VALIDATION = "held_out_validation"


class DecisionRewardError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class DecisionRewardEvidence:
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

        normalized = {}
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
        object.__setattr__(self, "candidate_utilities", MappingProxyType(dict(sorted(normalized.items()))))


@dataclass(frozen=True, slots=True)
class DecisionPromotionReport:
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


def _validate_partition(evidence, split):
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


def evaluate_decision_promotion(*, train_evidence, validation_evidence):
    candidate_ids = _validate_partition(train_evidence, Split.TRAIN)
    if _validate_partition(validation_evidence, Split.VAL) != candidate_ids:
        raise DecisionRewardError("candidate sets must match")

    means = {
        candidate_id: sum(record.candidate_utilities[candidate_id] for record in validation_evidence)
        / len(validation_evidence)
        for candidate_id in candidate_ids
    }
    selected = min(candidate_ids, key=lambda candidate_id: (-means[candidate_id], candidate_id))
    return DecisionPromotionReport(
        selected_candidate_id=selected,
        validation_mean_utilities=means,
        train_examples=len(train_evidence),
        validation_examples=len(validation_evidence),
    )
~~~

- [x] **Step 2: Replace decision/__init__.py preserving existing exports**

~~~python
from decision.reward_evidence import (
    DecisionPromotionReport,
    DecisionRewardError,
    DecisionRewardEvidence,
    EvidenceSource,
    evaluate_decision_promotion,
)
from decision.rule_based import RuleBasedPlanner

__all__ = [
    "DecisionPromotionReport",
    "DecisionRewardError",
    "DecisionRewardEvidence",
    "EvidenceSource",
    "RuleBasedPlanner",
    "evaluate_decision_promotion",
]
~~~

- [x] **Step 3: Verify green tests**

Run:

~~~powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_decision_reward_evidence.py
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_decision_model.py tests/test_strategy_ablation.py tests/test_pipeline_v1.py tests/test_decision_reward_evidence.py
~~~

Expected: all selected tests pass.

- [x] **Step 4: Commit implementation**

~~~powershell
git add decision/reward_evidence.py decision/__init__.py tests/test_decision_reward_evidence.py
git commit -m "feat: add decision reward evidence gate"
~~~

### Task 3: Update Existing Decision Documentation

**Files:**
- Modify: decision/README.md
- Test: tests/test_collaboration_docs.py

- [x] **Step 1: Add the current-status bullet**

~~~markdown
- decision.reward_evidence：已完成离线收益证据与晋级门禁。它只接受 train 的 cross_fitted 证据和 val 的 held_out_validation 证据；拒绝 test、训练内预测和候选集合漂移。当前没有交叉验证检测预测制品，因此它尚未训练或晋级新的 decision_v2。
~~~

- [x] **Step 2: Add this focused verification command**

~~~powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_decision_reward_evidence.py tests/test_decision_model.py tests/test_strategy_ablation.py
~~~

- [x] **Step 3: Run documentation checks and commit**

~~~powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py tests/test_decision_reward_evidence.py
git diff --check
git add decision/README.md
git commit -m "docs: clarify decision reward gate status"
~~~

### Task 4: Final Verification

**Files:**
- Verify: decision/reward_evidence.py
- Verify: tests/test_decision_reward_evidence.py
- Verify: decision/README.md

- [x] **Step 1: Confirm scope**

The diff must not retrain detectors, change Contracts v1 or Pipeline, read Split.TEST, modify raw data, or stage artifacts/models.

- [x] **Step 2: Run full regression and scope checks**

~~~powershell
& ".\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
git diff --check
git status --short
git log --oneline -4
~~~

Expected: zero test failures and only approved source, test, existing README, spec, and plan files on the branch.
