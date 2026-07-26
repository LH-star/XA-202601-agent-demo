"""Metadata-only online candidate selector for Contracts v1.

The selector operates **online** — it decides per‑frame whether a sample
should be a candidate for future incremental training.  It does **not**
train, update model weights, or copy restricted image data to Git.

Candidates are tracked with enough metadata to reconstruct a reproducible
offline replay: fixed seed, data version, source stage, frame id, and
selection reason.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from common.contracts import DetectionResult, ImageInput, IncrementalSelectionResult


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
        Fixed seed for reproducibility of any randomised selection logic.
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
        self._rng = random.Random(seed)
        self.items: list[CandidateRecord] = []

    # ------------------------------------------------------------------
    # Online selection (no training, no model update)
    # ------------------------------------------------------------------

    def select(
        self,
        item: ImageInput,
        detections: DetectionResult,
        *,
        stage: str = "",
    ) -> IncrementalSelectionResult:
        """Evaluate one frame and decide whether to keep it as a candidate.

        Parameters
        ----------
        item:
            Frame metadata and image array.
        detections:
            Detection results for the frame.
        stage:
            Source stage string (e.g. ``"base_train"``, ``"base_val"``)
            from the incremental manifest.  Recorded in the candidate log
            to enable stage‑aware replay.

        Returns
        -------
        IncrementalSelectionResult
            Structured result with selection decision and trace metadata.
        """
        maximum_score = max(detections.scores, default=0.0)
        selected = not detections.scores or maximum_score < self.uncertainty_threshold
        reason = "low_confidence" if selected else "not_selected"
        uncertainty = float(1.0 - maximum_score)

        if selected:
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
