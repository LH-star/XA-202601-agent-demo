"""Auditable static-OM tensor parity checks against frozen reference arrays."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.contracts import DetectionRequest
from detection.onnx_backend import decode_yolo_output, restore_yolo_original_coordinates
from deployment.ascend.runtime import AscendModelSession


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_tensor(
    expected: object,
    actual: object,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-3,
) -> dict[str, Any]:
    """Report strict, finite tensor comparison without changing caller data."""

    if atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be non-negative")
    reference = np.asarray(expected)
    observed = np.asarray(actual)
    report: dict[str, Any] = {
        "atol": atol,
        "rtol": rtol,
        "expected_shape": list(reference.shape),
        "actual_shape": list(observed.shape),
        "expected_dtype": str(reference.dtype),
        "actual_dtype": str(observed.dtype),
    }
    if reference.shape != observed.shape:
        return report | {"status": "fail", "reason": "shape_mismatch"}
    if not np.isfinite(reference).all():
        return report | {"status": "fail", "reason": "reference_contains_nan_or_inf"}
    if not np.isfinite(observed).all():
        return report | {"status": "fail", "reason": "actual_contains_nan_or_inf"}
    difference = np.abs(observed.astype(np.float64) - reference.astype(np.float64))
    max_abs_error = float(np.max(difference)) if difference.size else 0.0
    denominator = np.maximum(np.abs(reference.astype(np.float64)), np.finfo(np.float64).tiny)
    max_rel_error = float(np.max(difference / denominator)) if difference.size else 0.0
    status = "pass" if np.allclose(observed, reference, atol=atol, rtol=rtol) else "fail"
    return report | {
        "status": status,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
    }


def _box_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection_left_top = np.maximum(left[:2], right[:2])
    intersection_right_bottom = np.minimum(left[2:], right[2:])
    intersection = float(np.prod(np.maximum(intersection_right_bottom - intersection_left_top, 0.0)))
    left_area = float(np.prod(np.maximum(left[2:] - left[:2], 0.0)))
    right_area = float(np.prod(np.maximum(right[2:] - right[:2], 0.0)))
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def compare_yolo_detection_semantics(
    expected_raw: object,
    actual_raw: object,
    *,
    input_size: tuple[int, int],
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
    class_count: int = 4,
    model_input_size: int = 640,
    min_iou: float = 0.95,
    max_score_delta: float = 0.01,
    max_coordinate_delta_px: float = 0.25,
) -> dict[str, Any]:
    """Compare final YOLO detections after decoding, NMS, and coordinate restoration."""

    if not 0.0 <= min_iou <= 1.0 or max_score_delta < 0.0 or max_coordinate_delta_px < 0.0:
        raise ValueError(
            "min_iou must be in [0, 1] and score/coordinate tolerances must be non-negative"
        )
    request = DetectionRequest(
        frame_id="ascend_parity_frame",
        trace_id="ascend_parity_trace",
        input_size=input_size,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
    )
    expected_boxes, expected_scores, expected_labels = decode_yolo_output(
        np.asarray(expected_raw), request, class_count=class_count
    )
    actual_boxes, actual_scores, actual_labels = decode_yolo_output(
        np.asarray(actual_raw), request, class_count=class_count
    )
    expected_boxes = restore_yolo_original_coordinates(
        expected_boxes, request, model_input_size=model_input_size
    )
    actual_boxes = restore_yolo_original_coordinates(actual_boxes, request, model_input_size=model_input_size)

    used_actual: set[int] = set()
    matches: list[dict[str, Any]] = []
    for expected_index, (box, score, label) in enumerate(zip(expected_boxes, expected_scores, expected_labels)):
        candidates = [
            actual_index
            for actual_index, actual_label in enumerate(actual_labels)
            if actual_index not in used_actual and int(actual_label) == int(label)
        ]
        if not candidates:
            matches.append(
                {
                    "expected_index": expected_index,
                    "actual_index": None,
                    "label": int(label),
                    "iou": 0.0,
                    "score_delta": None,
                    "max_coordinate_delta_px": None,
                    "accepted_by": None,
                }
            )
            continue
        actual_index = max(candidates, key=lambda index: _box_iou(box, actual_boxes[index]))
        used_actual.add(actual_index)
        actual_box = actual_boxes[actual_index]
        iou = _box_iou(box, actual_box)
        score_delta = abs(float(score) - float(actual_scores[actual_index]))
        coordinate_delta = float(np.max(np.abs(actual_box - box)))
        accepted_by = (
            "iou"
            if iou >= min_iou
            else "coordinate_tolerance"
            if coordinate_delta <= max_coordinate_delta_px
            else None
        )
        matches.append(
            {
                "expected_index": expected_index,
                "actual_index": actual_index,
                "label": int(label),
                "iou": iou,
                "score_delta": score_delta,
                "max_coordinate_delta_px": coordinate_delta,
                "accepted_by": accepted_by,
            }
        )

    matched = [match for match in matches if match["actual_index"] is not None]
    min_observed_iou = min((float(match["iou"]) for match in matched), default=None)
    max_observed_score_delta = max((float(match["score_delta"]) for match in matched), default=None)
    max_observed_coordinate_delta = max(
        (float(match["max_coordinate_delta_px"]) for match in matched), default=None
    )
    status = (
        "pass"
        if len(expected_boxes) == len(actual_boxes)
        and len(matched) == len(expected_boxes)
        and all(
            match["accepted_by"] is not None and float(match["score_delta"]) <= max_score_delta
            for match in matched
        )
        else "fail"
    )
    return {
        "status": status,
        "expected_count": len(expected_boxes),
        "actual_count": len(actual_boxes),
        "criteria": {
            "min_iou": min_iou,
            "max_score_delta": max_score_delta,
            "max_coordinate_delta_px": max_coordinate_delta_px,
        },
        "min_iou": min_observed_iou,
        "max_score_delta": max_observed_score_delta,
        "max_coordinate_delta_px": max_observed_coordinate_delta,
        "matches": matches,
    }


def check_yolo_semantic_parity(
    *,
    expected_path: str | Path,
    actual_path: str | Path,
    output_path: str | Path,
    input_size: tuple[int, int],
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
    class_count: int = 4,
    model_input_size: int = 640,
    min_iou: float = 0.95,
    max_score_delta: float = 0.01,
    max_coordinate_delta_px: float = 0.25,
) -> dict[str, Any]:
    """Write final-detection parity evidence for a frozen CPU and OM output pair."""

    expected_file = Path(expected_path)
    actual_file = Path(actual_path)
    output = Path(output_path)
    for label, path in (("reference output", expected_file), ("actual OM output", actual_file)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    report = compare_yolo_detection_semantics(
        np.load(expected_file, allow_pickle=False),
        np.load(actual_file, allow_pickle=False),
        input_size=input_size,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        class_count=class_count,
        model_input_size=model_input_size,
        min_iou=min_iou,
        max_score_delta=max_score_delta,
        max_coordinate_delta_px=max_coordinate_delta_px,
    ) | {
        "expected_path": str(expected_file),
        "expected_sha256": _sha256(expected_file),
        "actual_path": str(actual_file),
        "actual_sha256": _sha256(actual_file),
        "input_size": list(input_size),
        "conf_threshold": conf_threshold,
        "nms_threshold": nms_threshold,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def check_model_parity(
    *,
    model_path: str | Path,
    input_path: str | Path,
    expected_path: str | Path,
    output_path: str | Path,
    actual_output_path: str | Path | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    device_id: int = 0,
    session_factory: Callable[..., Any] = AscendModelSession,
) -> dict[str, Any]:
    """Run one static OM input and write raw, reproducible comparison evidence."""

    model = Path(model_path)
    input_file = Path(input_path)
    expected_file = Path(expected_path)
    output = Path(output_path)
    for label, path in (("OM model", model), ("reference input", input_file), ("reference output", expected_file)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    input_value = np.load(input_file, allow_pickle=False)
    expected = np.load(expected_file, allow_pickle=False)
    with session_factory(model, device_id=device_id) as session:
        outputs = session.run(input_value)
        timing = getattr(session, "last_timing", None)
    if len(outputs) != 1:
        raise ValueError(f"Ascend model must return exactly one output, got {len(outputs)}")
    actual = outputs[0]
    report = compare_tensor(expected, actual, atol=atol, rtol=rtol) | {
        "model_path": str(model),
        "model_sha256": _sha256(model),
        "input_path": str(input_file),
        "input_sha256": _sha256(input_file),
        "expected_path": str(expected_file),
        "expected_sha256": _sha256(expected_file),
    }
    if actual_output_path is not None:
        actual_file = Path(actual_output_path)
        actual_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(actual_file, actual, allow_pickle=False)
        report["actual_output_path"] = str(actual_file)
        report["actual_output_sha256"] = _sha256(actual_file)
    if timing is not None:
        report["acl_timing_ms"] = {
            "h2d": timing.h2d_ms,
            "execute": timing.execute_ms,
            "d2h": timing.d2h_ms,
            "total": timing.total_ms,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
