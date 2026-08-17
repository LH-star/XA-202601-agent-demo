"""Ultralytics YOLO adapter implementing the Contracts v1 detector interface."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from common.contracts import DetectionRequest, DetectionResult, ImageInput
from common.errors import BackendUnavailable, ConfigError, RecoverableModelError
from detection.preprocessing import image_to_bgr_uint8


def _to_numpy(value: Any, dtype: np.dtype) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


class YoloDetector:
    def __init__(
        self,
        weights: str | Path,
        *,
        model_version: str,
        detector_id: str = "yolo",
        device: str = "cpu",
        model_input_size: int = 640,
        model: Any | None = None,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ConfigError("model_version must be a non-empty string")
        self.weights = Path(weights)
        self.model_version = model_version.strip()
        self.detector_id = detector_id
        self.device = device
        if isinstance(model_input_size, bool) or not isinstance(model_input_size, int) or model_input_size <= 0:
            raise ConfigError("model_input_size must be a positive integer")
        self.model_input_size = model_input_size
        if model is not None:
            self.model = model
            return
        if not self.weights.is_file():
            raise BackendUnavailable(f"YOLO weights do not exist: {self.weights}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise BackendUnavailable("Ultralytics is not installed") from exc
        try:
            self.model = YOLO(str(self.weights))
        except Exception as exc:
            raise BackendUnavailable(f"unable to load YOLO weights: {exc}") from exc

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        started = perf_counter()
        try:
            predictions = self.model.predict(
                source=image_to_bgr_uint8(item.image),
                imgsz=self.model_input_size,
                conf=request.conf_threshold,
                iou=request.nms_threshold,
                device=self.device,
                rect=False,
                verbose=False,
            )
            boxes_object = predictions[0].boxes
            if boxes_object is None:
                boxes: tuple[tuple[float, float, float, float], ...] = ()
                scores: tuple[float, ...] = ()
                labels: tuple[int, ...] = ()
            else:
                raw_boxes = _to_numpy(boxes_object.xyxy, np.float32).reshape(-1, 4)
                raw_scores = _to_numpy(boxes_object.conf, np.float32).reshape(-1)
                raw_labels = _to_numpy(boxes_object.cls, np.int64).reshape(-1)
                boxes = tuple(tuple(float(value) for value in box) for box in raw_boxes)
                scores = tuple(float(value) for value in raw_scores)
                labels = tuple(int(value) for value in raw_labels)
        except RecoverableModelError:
            raise
        except Exception as exc:
            raise RecoverableModelError(f"yolo_inference_failed: {exc}") from exc
        return DetectionResult(
            frame_id=item.meta.frame_id,
            trace_id=request.trace_id,
            boxes=boxes,
            scores=scores,
            labels=labels,
            coordinate_format="xyxy_pixels",
            model_version=self.model_version,
            inference_time_ms=(perf_counter() - started) * 1000.0,
        )
