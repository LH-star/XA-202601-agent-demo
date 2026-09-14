"""NumPy-only deterministic class-aware non-maximum suppression."""

from __future__ import annotations

import numpy as np


def _iou_against(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    left_top = np.maximum(box[:2], others[:, :2])
    right_bottom = np.minimum(box[2:], others[:, 2:])
    intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
    box_area = np.prod(np.maximum(box[2:] - box[:2], 0.0))
    other_areas = np.prod(np.maximum(others[:, 2:] - others[:, :2], 0.0), axis=1)
    union = box_area + other_areas - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.0)


def class_aware_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    """Return stable score-descending indices after per-class NMS."""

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
