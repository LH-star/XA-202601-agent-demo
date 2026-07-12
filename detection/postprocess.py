"""Backend-independent V1 detector result filtering."""

from __future__ import annotations

from common.contracts import DetectionResult


def filter_by_confidence(result: DetectionResult, threshold: float) -> DetectionResult:
    """Remove lower-confidence boxes without changing original-image coordinates."""
    kept = [index for index, score in enumerate(result.scores) if score >= threshold]
    return DetectionResult(
        frame_id=result.frame_id,
        trace_id=result.trace_id,
        boxes=tuple(result.boxes[index] for index in kept),
        scores=tuple(result.scores[index] for index in kept),
        labels=tuple(result.labels[index] for index in kept),
        coordinate_format=result.coordinate_format,
        model_version=result.model_version,
        inference_time_ms=result.inference_time_ms,
        warnings=result.warnings,
    )
