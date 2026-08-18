"""Development-only planning and ranking for scene-model candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable

from scene_understanding.group_validation import build_development_group_folds


_CANDIDATE_IDS = ("scene_baseline", "scene_robust_intensity")


class CandidateExperimentError(ValueError):
    """Raised when candidate metrics cannot form an auditable ranking."""


@dataclass(frozen=True, slots=True)
class CandidateFoldMetrics:
    candidate_id: str
    fold_index: int
    macro_f1: float
    ir_air_recall: float

    def __post_init__(self) -> None:
        if self.candidate_id not in _CANDIDATE_IDS:
            raise CandidateExperimentError("unknown scene candidate")
        if self.fold_index < 0:
            raise CandidateExperimentError("fold_index must be non-negative")
        for value in (self.macro_f1, self.ir_air_recall):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise CandidateExperimentError("candidate metrics must be finite")
            if not 0.0 <= float(value) <= 1.0:
                raise CandidateExperimentError("candidate metrics must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class CandidateSummary:
    candidate_id: str
    mean_macro_f1: float
    minimum_macro_f1: float
    mean_ir_air_recall: float
    fold_count: int


def summarize_candidate_folds(
    reports: Iterable[CandidateFoldMetrics], *, expected_fold_count: int
) -> tuple[CandidateSummary, ...]:
    """Rank complete candidate fold reports without making a promotion decision."""
    if expected_fold_count <= 0:
        raise CandidateExperimentError("expected_fold_count must be positive")
    by_candidate: dict[str, list[CandidateFoldMetrics]] = {}
    for report in reports:
        by_candidate.setdefault(report.candidate_id, []).append(report)
    summaries: list[CandidateSummary] = []
    for candidate_id in _CANDIDATE_IDS:
        values = by_candidate.get(candidate_id, [])
        if len(values) != expected_fold_count or {value.fold_index for value in values} != set(range(expected_fold_count)):
            raise CandidateExperimentError("each candidate must provide every development fold exactly once")
        summaries.append(
            CandidateSummary(
                candidate_id=candidate_id,
                mean_macro_f1=sum(value.macro_f1 for value in values) / expected_fold_count,
                minimum_macro_f1=min(value.macro_f1 for value in values),
                mean_ir_air_recall=sum(value.ir_air_recall for value in values) / expected_fold_count,
                fold_count=expected_fold_count,
            )
        )
    return tuple(
        sorted(
            summaries,
            key=lambda value: (
                -value.mean_macro_f1,
                -value.minimum_macro_f1,
                -value.mean_ir_air_recall,
                value.candidate_id,
            ),
        )
    )


def write_candidate_dry_run_report(
    *,
    split_manifest_path: str | Path,
    output_path: str | Path,
    fold_count: int = 3,
    seed: int = 20260705,
) -> dict[str, object]:
    """Write a pre-training plan proving that candidate jobs exclude test rows."""
    folds = build_development_group_folds(split_manifest_path, fold_count=fold_count, seed=seed)
    jobs = [
        {
            "candidate_id": candidate_id,
            "fold_index": fold.fold_index,
            "training_samples": len(fold.training_filenames),
            "validation_samples": len(fold.validation_filenames),
            "validation_group_keys": [list(key) for key in fold.validation_group_keys],
        }
        for candidate_id in _CANDIDATE_IDS
        for fold in folds
    ]
    report: dict[str, object] = {
        "status": "dry_run",
        "split_manifest_path": Path(split_manifest_path).as_posix(),
        "seed": seed,
        "fold_count": fold_count,
        "candidate_ids": list(_CANDIDATE_IDS),
        "job_count": len(jobs),
        "test_used": False,
        "jobs": jobs,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
