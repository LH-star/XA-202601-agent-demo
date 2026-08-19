"""Per-frame detection reward utilities for offline decision experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


def _finite_number(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be a finite number")
    return number


@dataclass(frozen=True, slots=True)
class DetectionBox:
    """A single labelled detection or target in xyxy pixel coordinates."""

    label: int
    score: float
    box: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if isinstance(self.label, bool) or not isinstance(self.label, int) or self.label < 0:
            raise ValueError("label must be a non-negative integer")

        score = _finite_number(self.score, field_name="score")
        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be between 0 and 1")

        if not isinstance(self.box, tuple) or len(self.box) != 4:
            raise ValueError("box must be an (x1, y1, x2, y2) tuple")
        x1, y1, x2, y2 = (
            _finite_number(value, field_name="box coordinate") for value in self.box
        )
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box must have positive area")
        if not math.isfinite((x2 - x1) * (y2 - y1)):
            raise ValueError("box must have a finite area")

        object.__setattr__(self, "score", score)
        object.__setattr__(self, "box", (x1, y1, x2, y2))


def _iou(left: DetectionBox, right: DetectionBox) -> float:
    left_x1, left_y1, left_x2, left_y2 = left.box
    right_x1, right_y1, right_x2, right_y2 = right.box
    intersection_width = max(0.0, min(left_x2, right_x2) - max(left_x1, right_x1))
    intersection_height = max(0.0, min(left_y2, right_y2) - max(left_y1, right_y1))
    intersection = intersection_width * intersection_height
    if intersection == 0.0:
        return 0.0

    left_area = (left_x2 - left_x1) * (left_y2 - left_y1)
    right_area = (right_x2 - right_x1) * (right_y2 - right_y1)
    scale = max(left_area, right_area, intersection)
    normalized_union = (
        left_area / scale + right_area / scale - intersection / scale
    )
    iou = (intersection / scale) / normalized_union
    return min(1.0, max(0.0, iou))


def _canonical_target_key(target: DetectionBox) -> tuple[int, float, float, float, float]:
    return (target.label, *target.box)


def frame_f1_at_iou50(
    predictions: Iterable[DetectionBox],
    targets: Iterable[DetectionBox],
) -> float:
    """Return class-aware greedy per-frame F1 at IoU >= 0.50."""

    ordered_predictions = list(predictions)
    materialized_targets = sorted(targets, key=_canonical_target_key)
    if not ordered_predictions and not materialized_targets:
        return 1.0
    if not ordered_predictions or not materialized_targets:
        return 0.0

    used_target_indices: set[int] = set()
    true_positives = 0
    for _, prediction in sorted(
        enumerate(ordered_predictions), key=lambda item: (-item[1].score, item[0])
    ):
        best_target_index: int | None = None
        best_iou = 0.50
        for target_index, target in enumerate(materialized_targets):
            if target_index in used_target_indices or target.label != prediction.label:
                continue
            iou = _iou(prediction, target)
            if iou >= 0.50 and (best_target_index is None or iou > best_iou):
                best_target_index = target_index
                best_iou = iou
        if best_target_index is not None:
            used_target_indices.add(best_target_index)
            true_positives += 1

    false_positives = len(ordered_predictions) - true_positives
    false_negatives = len(materialized_targets) - true_positives
    return (2.0 * true_positives) / (2.0 * true_positives + false_positives + false_negatives)
