"""Backend-independent filtering for detector outputs."""

import numpy as np

from common.contracts import DetectionResult


def filter_by_confidence(result: DetectionResult, threshold: float) -> DetectionResult:
    """Remove detections below the strategy threshold without changing coordinates."""
    keep = np.asarray(result.scores) >= threshold
    return DetectionResult(
        boxes=np.asarray(result.boxes)[keep],
        scores=np.asarray(result.scores)[keep],
        labels=np.asarray(result.labels)[keep],
        inference_time=result.inference_time,
        model_version=result.model_version,
        warnings=result.warnings,
    )

