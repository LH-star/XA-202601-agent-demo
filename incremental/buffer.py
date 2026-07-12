"""Metadata-only online candidate selector for Contracts v1."""

from __future__ import annotations

from common.contracts import DetectionResult, ImageInput, IncrementalSelectionResult


class IncrementalBuffer:
    """Buffer candidate metadata without training or copying restricted image data."""

    def __init__(self, uncertainty_threshold: float = 0.35) -> None:
        self.uncertainty_threshold = uncertainty_threshold
        self.items: list[dict[str, str]] = []

    def select(self, item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult:
        maximum_score = max(detections.scores, default=0.0)
        selected = not detections.scores or maximum_score < self.uncertainty_threshold
        if selected:
            self.items.append({"frame_id": item.meta.frame_id, "image_path": str(item.meta.image_path)})
        return IncrementalSelectionResult(
            frame_id=item.meta.frame_id,
            trace_id=detections.trace_id,
            selected=selected,
            reason="low_confidence" if selected else "not_selected",
            uncertainty_score=float(1.0 - maximum_score),
            selector_version="incremental_buffer_v1",
            warnings=("incremental_selection_only",),
        )

    @property
    def size(self) -> int:
        return len(self.items)
