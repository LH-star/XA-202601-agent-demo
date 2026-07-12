"""Image-content reference detector implementing Contracts v1."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from common.contracts import DetectionRequest, DetectionResult, ImageInput


class BaselineDetector:
    """Produce one bright-region box for integration testing, not benchmark scoring."""

    def __init__(self, class_count: int, detector_id: str = "baseline") -> None:
        if class_count <= 0:
            raise ValueError("class_count must be positive")
        self.class_count = class_count
        self.detector_id = detector_id

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        started = perf_counter()
        gray = item.image.astype(np.float32)
        if gray.ndim == 3:
            gray = gray.mean(axis=2)
        threshold = gray.mean() + max(gray.std(), 1.0)
        ys, xs = np.where(gray >= threshold)
        if len(xs) < 16:
            boxes: tuple[tuple[float, float, float, float], ...] = ()
            scores: tuple[float, ...] = ()
            labels: tuple[int, ...] = ()
        else:
            score = float(np.clip((gray[ys, xs].mean() - gray.mean()) / 255.0, 0.05, 0.95))
            if score < request.conf_threshold:
                boxes, scores, labels = (), (), ()
            else:
                boxes = ((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),)
                scores = (score,)
                labels = (0,)
        return DetectionResult(
            frame_id=item.meta.frame_id,
            trace_id=request.trace_id,
            boxes=boxes,
            scores=scores,
            labels=labels,
            coordinate_format="xyxy_pixels",
            model_version=f"{self.detector_id}_baseline_v1",
            inference_time_ms=(perf_counter() - started) * 1000.0,
            warnings=("reference_detector",),
        )
