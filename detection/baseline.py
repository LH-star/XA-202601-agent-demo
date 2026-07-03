"""Image-content baseline detector for integration demonstration only."""

from time import perf_counter

import numpy as np

from common.contracts import DetectionResult, ImageInput, StrategyResult


class BaselineDetector:
    def __init__(self, class_count: int) -> None:
        if class_count <= 0:
            raise ValueError("class_count must be positive")
        self.class_count = class_count

    def detect(self, item: ImageInput, strategy: StrategyResult) -> DetectionResult:
        started = perf_counter()
        gray = item.image.astype(np.float32)
        if gray.ndim == 3:
            gray = gray.mean(axis=2)
        threshold = gray.mean() + max(gray.std(), 1.0)
        ys, xs = np.where(gray >= threshold)
        if len(xs) < 16:
            boxes = np.empty((0, 4), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)
            labels = np.empty((0,), dtype=np.int64)
        else:
            boxes = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float32)
            contrast = float(np.clip((gray[ys, xs].mean() - gray.mean()) / 255.0, 0.05, 0.95))
            scores = np.array([contrast], dtype=np.float32)
            labels = np.array([0], dtype=np.int64)
        return DetectionResult(
            boxes=boxes,
            scores=scores,
            labels=labels,
            inference_time=perf_counter() - started,
            model_version="baseline-0.1.0",
            warnings=("Smoke-test detector; replace with trained YOLO/ONNX/OM backend",),
        )

