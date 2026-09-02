"""ONNX Runtime adapter for the frozen static-shape YOLO v1 detector export."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from common.contracts import DetectionRequest, DetectionResult, ImageInput
from common.errors import BackendUnavailable, ConfigError, RecoverableModelError
from detection.preprocessing import letterbox_bgr_to_rgb_chw_float32


def _letterbox_geometry(width: int, height: int, model_input_size: int) -> tuple[float, int, int]:
    ratio = min(model_input_size / height, model_input_size / width)
    resized_width = int(round(width * ratio))
    resized_height = int(round(height * ratio))
    pad_width = model_input_size - resized_width
    pad_height = model_input_size - resized_height
    return ratio, int(round(pad_width / 2 - 0.1)), int(round(pad_height / 2 - 0.1))


def _iou_against(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    left_top = np.maximum(box[:2], others[:, :2])
    right_bottom = np.minimum(box[2:], others[:, 2:])
    intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
    box_area = np.prod(np.maximum(box[2:] - box[:2], 0.0))
    other_areas = np.prod(np.maximum(others[:, 2:] - others[:, :2], 0.0), axis=1)
    union = box_area + other_areas - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.0)


def _class_aware_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    kept: list[int] = []
    for label in np.unique(labels):
        candidates = np.flatnonzero(labels == label)
        order = candidates[np.lexsort((candidates, -scores[candidates]))]
        while order.size:
            selected = int(order[0])
            kept.append(selected)
            if order.size == 1:
                break
            remaining = order[1:]
            order = remaining[_iou_against(boxes[selected], boxes[remaining]) <= threshold]
    return np.asarray(sorted(kept, key=lambda index: (-float(scores[index]), index)), dtype=np.int64)


def decode_yolo_output(
    raw_output: np.ndarray,
    request: DetectionRequest,
    *,
    class_count: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one static YOLO tensor into NMS-filtered letterbox coordinates."""

    raw = np.asarray(raw_output, dtype=np.float32)
    expected_channels = 4 + class_count
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != expected_channels:
        raise RecoverableModelError(
            f"onnx_yolo_unexpected output shape: expected [1, {expected_channels}, candidates], got {raw.shape}"
        )
    if not np.isfinite(raw).all():
        raise RecoverableModelError("onnx_yolo_output_contains_nan_or_inf")
    candidates = raw[0].T
    class_scores = candidates[:, 4:]
    labels = np.argmax(class_scores, axis=1).astype(np.int64)
    scores = class_scores[np.arange(candidates.shape[0]), labels]
    xywh = candidates[:, :4]
    boxes = np.column_stack(
        (
            xywh[:, 0] - xywh[:, 2] / 2.0,
            xywh[:, 1] - xywh[:, 3] / 2.0,
            xywh[:, 0] + xywh[:, 2] / 2.0,
            xywh[:, 1] + xywh[:, 3] / 2.0,
        )
    ).astype(np.float32, copy=False)
    valid = (scores >= request.conf_threshold) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
    if not boxes.size:
        return boxes.reshape(0, 4), scores.reshape(0), labels.reshape(0)
    indices = _class_aware_nms(boxes, scores, labels, request.nms_threshold)
    return boxes[indices], scores[indices], labels[indices]


def restore_yolo_original_coordinates(
    boxes: np.ndarray,
    request: DetectionRequest,
    *,
    model_input_size: int = 640,
) -> np.ndarray:
    """Map letterbox-space boxes to the original input image pixel coordinates."""

    width, height = request.input_size
    ratio, left, top = _letterbox_geometry(width, height, model_input_size)
    restored = boxes.astype(np.float32, copy=True)
    restored[:, (0, 2)] = (restored[:, (0, 2)] - left) / ratio
    restored[:, (1, 3)] = (restored[:, (1, 3)] - top) / ratio
    restored[:, (0, 2)] = np.clip(restored[:, (0, 2)], 0.0, float(width))
    restored[:, (1, 3)] = np.clip(restored[:, (1, 3)], 0.0, float(height))
    return restored


class OnnxYoloDetector:
    """Decode the project-owned static `[1, 4 + classes, candidates]` YOLO export."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str,
        detector_id: str = "yolo",
        model_input_size: int = 640,
        class_count: int = 4,
        backend: Any | None = None,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ConfigError("model_version must be a non-empty string")
        if isinstance(model_input_size, bool) or not isinstance(model_input_size, int) or model_input_size <= 0:
            raise ConfigError("model_input_size must be a positive integer")
        if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count <= 0:
            raise ConfigError("class_count must be a positive integer")
        self.model_path = Path(model_path)
        self.model_version = model_version.strip()
        self.detector_id = detector_id
        self.model_input_size = model_input_size
        self.class_count = class_count
        if backend is not None:
            self.runtime = backend
            return
        if not self.model_path.is_file():
            raise BackendUnavailable(f"ONNX model does not exist: {self.model_path}")
        try:
            # Keep host postprocessing importable for Ascend OM adapters.
            from deployment.onnx_runtime_backend import ONNXRuntimeBackend

            self.runtime = ONNXRuntimeBackend(self.model_path)
        except Exception as exc:
            raise BackendUnavailable(f"unable to load detector ONNX model: {exc}") from exc

    def _decode(self, raw_output: np.ndarray, request: DetectionRequest) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return decode_yolo_output(raw_output, request, class_count=self.class_count)

    def _restore_original_coordinates(self, boxes: np.ndarray, request: DetectionRequest) -> np.ndarray:
        return restore_yolo_original_coordinates(boxes, request, model_input_size=self.model_input_size)

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        started = perf_counter()
        try:
            input_value = letterbox_bgr_to_rgb_chw_float32(item.image, self.model_input_size)
            outputs = self.runtime.run(input_value)
            if len(outputs) != 1:
                raise RecoverableModelError(f"onnx_yolo_unexpected output count: expected 1, got {len(outputs)}")
            boxes, scores, labels = self._decode(outputs[0], request)
            boxes = self._restore_original_coordinates(boxes, request)
        except RecoverableModelError:
            raise
        except Exception as exc:
            raise RecoverableModelError(f"onnx_yolo_inference_failed: {exc}") from exc
        return DetectionResult(
            frame_id=item.meta.frame_id,
            trace_id=request.trace_id,
            boxes=tuple(tuple(float(value) for value in box) for box in boxes),
            scores=tuple(float(score) for score in scores),
            labels=tuple(int(label) for label in labels),
            coordinate_format="xyxy_pixels",
            model_version=self.model_version,
            inference_time_ms=(perf_counter() - started) * 1000.0,
        )
