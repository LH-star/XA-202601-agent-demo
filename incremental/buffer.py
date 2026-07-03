"""Metadata-only injection buffer; it never copies restricted images."""

from common.contracts import ImageInput, PipelineResult


class IncrementalBuffer:
    def __init__(self, uncertainty_threshold: float = 0.35) -> None:
        self.uncertainty_threshold = uncertainty_threshold
        self.items: list[dict[str, str]] = []

    def consider(self, item: ImageInput, result: PipelineResult) -> bool:
        scores = result.detections.scores
        uncertain = len(scores) == 0 or float(scores.max()) < self.uncertainty_threshold
        if uncertain:
            self.items.append({"image_id": item.image_id, "path": str(item.source_path)})
        return uncertain

    @property
    def size(self) -> int:
        return len(self.items)

