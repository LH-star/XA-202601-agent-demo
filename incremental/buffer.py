"""Metadata-only online candidate selector for Contracts v1.

The selector operates **online** — it decides per‑frame whether a sample
should be a candidate for future incremental training.  It does **not**
train, update model weights, or copy restricted image data to Git.

Candidates are tracked with metadata: data version, source stage (derived
from the frameʼs split), frame id, and selection reason.  This metadata is
used to identify hard or uncertain samples for possible future inclusion
in incremental rounds — it is **not** a replay buffer and does not store,
copy, or reconstruct old base images or labels.

Selection is a deterministic threshold decision — lower confidence scores
fall below the threshold and trigger candidacy.  There is no randomised
component; the ``seed`` field is retained solely for traceability in
snapshots and logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from common.contracts import (
    DetectionResult,
    ImageInput,
    IncrementalSelectionResult,
    Split,
)

# Split → stage mapping for deriving the source stage from approved
# input metadata.  The selector does *not* accept a free‑form stage
# parameter — it infers the stage from ``item.meta.split``.
_SPLIT_TO_STAGE: dict[Split, str] = {
    Split.TRAIN: "base_train",
    Split.VAL: "base_val",
    Split.TEST: "base_test",
    Split.INCREMENTAL: "incremental",
}

# Splits whose samples must never enter the training candidate pool.
# This set exists to prevent test‑/validation‑set leakage into future
# incremental KD training rounds.
_EVAL_ONLY_SPLITS: frozenset[Split] = frozenset({Split.VAL, Split.TEST})


@dataclass
class CandidateRecord:
    """Lightweight record of a selected candidate.

    Stores metadata only — no image or label data is copied.
    """

    frame_id: str
    image_path: str
    stage: str
    reason: str
    uncertainty_score: float


class IncrementalBuffer:
    """Buffer candidate metadata without training or copying restricted image data.

    Parameters
    ----------
    uncertainty_threshold:
        Score below which a frame is considered a candidate (lower
        confidence → more likely to be selected).
    seed:
        Traceability seed recorded in snapshots.  The current selection
        logic is deterministic and does **not** consume this seed.
    data_version:
        Identifier for the data split version (e.g. ``"base_split_v1"``).
    """

    def __init__(
        self,
        uncertainty_threshold: float = 0.35,
        seed: int = 42,
        data_version: str = "base_split_v1",
    ) -> None:
        self.uncertainty_threshold = uncertainty_threshold
        self.seed = seed
        self.data_version = data_version
        self.items: list[CandidateRecord] = []

    # ------------------------------------------------------------------
    # Online selection (no training, no model update)
    # ------------------------------------------------------------------

    def select(
        self,
        item: ImageInput,
        detections: DetectionResult,
    ) -> IncrementalSelectionResult:
        """Evaluate one frame and decide whether to keep it as a candidate.

        Implements :class:`common.interfaces.IncrementalSelector`.

        The source stage is derived from ``item.meta.split``.  Frames whose
        split is ``VAL`` or ``TEST`` are **never** buffered (they are
        evaluation‑only) — the selection result is still returned so the
        pipeline can log the decision, but no candidate record is stored.

        Parameters
        ----------
        item:
            Frame metadata and image array.
        detections:
            Detection results for the frame.

        Returns
        -------
        IncrementalSelectionResult
            Structured result with selection decision and trace metadata.
        """
        maximum_score = max(detections.scores, default=0.0)
        selected = not detections.scores or maximum_score < self.uncertainty_threshold
        reason = "low_confidence" if selected else "not_selected"
        uncertainty = float(1.0 - maximum_score)

        # Derive stage from approved input metadata — never from a free-form
        # caller parameter that the public protocol does not declare.
        split = item.meta.split
        stage = _SPLIT_TO_STAGE.get(split, split.value)

        # Evaluation-only splits must never enter the training candidate pool.
        can_buffer = split not in _EVAL_ONLY_SPLITS

        if selected and can_buffer:
            self.items.append(
                CandidateRecord(
                    frame_id=item.meta.frame_id,
                    image_path=str(item.meta.image_path),
                    stage=stage,
                    reason=reason,
                    uncertainty_score=uncertainty,
                )
            )

        return IncrementalSelectionResult(
            frame_id=item.meta.frame_id,
            trace_id=detections.trace_id,
            selected=selected,
            reason=reason,
            uncertainty_score=uncertainty,
            selector_version="incremental_buffer_v1",
            warnings=("incremental_selection_only",),
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self.items)

    def snapshot(self) -> dict[str, Any]:
        """Return a reproducible summary of the current buffer state."""
        return {
            "data_version": self.data_version,
            "seed": self.seed,
            "uncertainty_threshold": self.uncertainty_threshold,
            "candidate_count": len(self.items),
            "candidate_frame_ids": [r.frame_id for r in self.items],
            "stages_seen": sorted({r.stage for r in self.items if r.stage}),
        }
