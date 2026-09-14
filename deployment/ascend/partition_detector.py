"""Deterministic old/new class partition fusion for incremental detection."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from common.contracts import DetectionRequest, DetectionResult, ImageInput
from common.errors import ConfigError, RecoverableModelError
from detection.nms import class_aware_nms


class ClassPartitionDetector:
    """Fuse a base detector's old classes with an incremental detector's new classes."""

    def __init__(
        self,
        old_detector: Any,
        new_detector: Any,
        *,
        nms_threshold: float,
        detector_id: str = "class_partition",
        old_classes: tuple[int, ...] = (0, 1, 2, 3),
        new_classes: tuple[int, ...] = (4, 5),
    ) -> None:
        if old_detector is new_detector:
            raise ConfigError("old and new detectors must be distinct")
        if not isinstance(detector_id, str) or not detector_id.strip():
            raise ConfigError("detector_id must be a non-empty string")
        if not isinstance(nms_threshold, (int, float)) or isinstance(nms_threshold, bool) or not 0.0 <= nms_threshold <= 1.0:
            raise ConfigError("nms_threshold must be between 0 and 1")
        if not old_classes or not new_classes or set(old_classes) & set(new_classes):
            raise ConfigError("old and new class partitions must be non-empty and disjoint")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (*old_classes, *new_classes)):
            raise ConfigError("class partitions must contain non-negative integers")
        self.old_detector = old_detector
        self.new_detector = new_detector
        self.nms_threshold = float(nms_threshold)
        self.detector_id = detector_id.strip()
        self.old_classes = frozenset(old_classes)
        self.new_classes = frozenset(new_classes)
        self._closed = False

    @staticmethod
    def _child_version(detector: Any, result: DetectionResult | None = None) -> str:
        value = getattr(detector, "model_version", None)
        if value is None and result is not None:
            value = result.model_version
        if not isinstance(value, str) or not value.strip():
            raise RecoverableModelError("class_partition_child_model_version_missing")
        return value.strip()

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        if self._closed:
            raise RecoverableModelError("class partition detector is closed")
        started = perf_counter()
        old = self.old_detector.detect(item, request)
        new = self.new_detector.detect(item, request)
        self._validate_child_result(old, request, "old")
        self._validate_child_result(new, request, "new")
        model_version = f"class_partition_v1:{self._child_version(self.old_detector, old)}+{self._child_version(self.new_detector, new)}"

        warnings = ["class_partition_fusion"]
        warnings.extend(old.warnings)
        warnings.extend(new.warnings)
        old_boxes, old_scores, old_labels, old_dropped = self._partition(old, self.old_classes)
        new_boxes, new_scores, new_labels, new_dropped = self._partition(new, self.new_classes)
        if old_dropped or new_dropped:
            warnings.append("partition_out_of_range")

        boxes = np.concatenate((old_boxes, new_boxes), axis=0)
        scores = np.concatenate((old_scores, new_scores), axis=0)
        labels = np.concatenate((old_labels, new_labels), axis=0)
        if boxes.shape[0]:
            indices = class_aware_nms(boxes, scores, labels, request.nms_threshold)
            boxes, scores, labels = boxes[indices], scores[indices], labels[indices]
        return DetectionResult(
            frame_id=item.meta.frame_id,
            trace_id=request.trace_id,
            boxes=tuple(tuple(float(value) for value in box) for box in boxes),
            scores=tuple(float(value) for value in scores),
            labels=tuple(int(value) for value in labels),
            coordinate_format="xyxy_pixels",
            model_version=model_version,
            inference_time_ms=(perf_counter() - started) * 1000.0,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    @staticmethod
    def _validate_child_result(result: DetectionResult, request: DetectionRequest, source: str) -> None:
        if result.frame_id != request.frame_id:
            raise RecoverableModelError(f"class_partition_{source}_frame_id_mismatch")
        if result.trace_id != request.trace_id:
            raise RecoverableModelError(f"class_partition_{source}_trace_id_mismatch")
        if result.coordinate_format != "xyxy_pixels":
            raise RecoverableModelError(f"class_partition_{source}_coordinate_format_mismatch")

    @staticmethod
    def _partition(
        result: DetectionResult,
        accepted: frozenset[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        labels = np.asarray(result.labels, dtype=np.int64)
        mask = np.asarray([label in accepted for label in result.labels], dtype=bool)
        boxes = np.asarray(result.boxes, dtype=np.float32).reshape((-1, 4))
        scores = np.asarray(result.scores, dtype=np.float32)
        return boxes[mask], scores[mask], labels[mask], bool(np.any(~mask))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for detector in (self.old_detector, self.new_detector):
            close = getattr(detector, "close", None)
            if callable(close):
                close()
