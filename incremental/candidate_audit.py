"""Deterministic helpers for R2-only incremental candidate audits."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math


_OLD_CLASS_IDS = frozenset({0, 1, 2, 3})
_NEW_CLASS_IDS = frozenset({4, 5})
_VALIDATION_POLICY = {
    "strategy": "stratified_holdout_v1",
    "fraction": 0.2,
    "seed": 20260705,
}


class CandidateAuditError(ValueError):
    """Raised when R2 candidate evidence is incomplete or ineligible."""


def parse_r2_audit_data(value: object, *, expected_sensor: str) -> dict[str, str]:
    """Validate that an audit remains inside the released R2 training route."""
    if not isinstance(value, Mapping):
        raise CandidateAuditError("incremental data config must be a mapping")
    if expected_sensor not in {"IR", "SAR"}:
        raise CandidateAuditError("expected_sensor must be IR or SAR")
    if value.get("source_is_official_incremental_round") is not True:
        raise CandidateAuditError("candidate audit requires the official incremental data route")
    if value.get("sensor_type") != expected_sensor:
        raise CandidateAuditError("incremental data sensor does not match the candidate")
    if value.get("stage_filter") != ["incremental_round_1"]:
        raise CandidateAuditError("incremental data stage_filter must be [incremental_round_1]")
    if value.get("old_class_ids") != [0, 1, 2, 3] or value.get("new_class_ids") != [4, 5]:
        raise CandidateAuditError("incremental data must preserve the released old and new class IDs")
    validation_split = value.get("validation_split")
    if not isinstance(validation_split, Mapping) or any(
        validation_split.get(field) != expected for field, expected in _VALIDATION_POLICY.items()
    ):
        raise CandidateAuditError("incremental data validation policy is not frozen")
    result: dict[str, str] = {}
    for field in ("train", "val"):
        path = value.get(field)
        if not isinstance(path, str) or not path.strip():
            raise CandidateAuditError(f"incremental data {field} list is missing")
        result[field] = path.strip()
    return result


def _score(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CandidateAuditError(f"{field} must be a finite score")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise CandidateAuditError(f"{field} must be within [0, 1]")
    return result


def summarize_validation_map50(
    class_map50: Mapping[int, float], *, observed_class_ids: set[int]
) -> dict[str, object]:
    """Summarize an R2 validation result without inventing unseen old classes."""
    if not observed_class_ids <= _OLD_CLASS_IDS | _NEW_CLASS_IDS:
        raise CandidateAuditError("observed classes must be within the six released classes")
    observed_old = sorted(observed_class_ids & _OLD_CLASS_IDS)
    if not observed_old:
        raise CandidateAuditError("validation has no observed old classes")
    if not _NEW_CLASS_IDS <= observed_class_ids:
        raise CandidateAuditError("validation must contain both new classes")

    required = set(observed_old) | _NEW_CLASS_IDS
    missing = sorted(class_id for class_id in required if class_id not in class_map50)
    if missing:
        if any(class_id in _NEW_CLASS_IDS for class_id in missing):
            raise CandidateAuditError("validation is missing metrics for new classes")
        raise CandidateAuditError(f"validation is missing metrics for observed old classes: {missing}")

    scores = {class_id: _score(class_map50[class_id], f"class {class_id} map50") for class_id in required}
    return {
        "old_class_proxy_map50": sum(scores[class_id] for class_id in observed_old) / len(observed_old),
        "new_class_map50": sum(scores[class_id] for class_id in sorted(_NEW_CLASS_IDS)) / len(_NEW_CLASS_IDS),
        "observed_old_class_ids": observed_old,
        "unobserved_old_class_ids": sorted(_OLD_CLASS_IDS - set(observed_old)),
    }


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(0.0, float(left[3]) - float(left[1]))
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(0.0, float(right[3]) - float(right[1]))
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def old_class_prediction_drift(
    teacher: Sequence[tuple[int, float, Sequence[float]]],
    candidate: Sequence[tuple[int, float, Sequence[float]]],
) -> float:
    """Return a bounded old-class prediction drift after greedy same-label matching.

    A match contributes the mean of confidence drift and box drift; an unmatched
    prediction contributes the maximum drift of one. This is a tie-break
    diagnostic only, not a KRR estimate.
    """
    teacher_old = [item for item in teacher if item[0] in _OLD_CLASS_IDS]
    candidate_old = [item for item in candidate if item[0] in _OLD_CLASS_IDS]
    if not teacher_old and not candidate_old:
        return 0.0

    unmatched = set(range(len(candidate_old)))
    penalty = 0.0
    for label, score, box in teacher_old:
        matches = [
            (index, _iou(box, candidate_box))
            for index, (candidate_label, _, candidate_box) in enumerate(candidate_old)
            if index in unmatched and candidate_label == label
        ]
        if not matches:
            penalty += 1.0
            continue
        index, overlap = max(matches, key=lambda item: item[1])
        candidate_score = _score(candidate_old[index][1], "candidate confidence")
        penalty += ((1.0 - overlap) + abs(_score(score, "teacher confidence") - candidate_score)) / 2.0
        unmatched.remove(index)
    penalty += float(len(unmatched))
    return penalty / max(len(teacher_old), len(candidate_old))


def summarize_saturation(counts: Iterable[int], *, max_det: int) -> dict[str, object]:
    """Accept finite, nonempty R2 scans that do not hit the output cap."""
    if max_det < 1:
        raise CandidateAuditError("max_det must be positive")
    values = list(counts)
    if not values:
        raise CandidateAuditError("saturation scan has no images")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        raise CandidateAuditError("prediction counts must be non-negative integers")
    saturated = sum(value >= max_det for value in values)
    if saturated:
        raise CandidateAuditError("candidate output is saturated at max_det")
    total = sum(values)
    if total == 0:
        raise CandidateAuditError("saturation scan has no predictions")
    return {
        "images_scanned": len(values),
        "prediction_boxes_total": total,
        "prediction_boxes_max": max(values),
        "empty_images": sum(value == 0 for value in values),
        "saturated_images": saturated,
        "status": "passed",
    }


def build_selection_metric(
    *,
    candidate_id: str,
    sensor_type: str,
    metadata: Mapping[str, object],
    validation_summary: Mapping[str, object],
    teacher_drift: float,
    saturation: Mapping[str, object],
) -> dict[str, object]:
    """Create the strict selector payload from one R2-only candidate audit."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise CandidateAuditError("candidate_id must be a non-empty string")
    if sensor_type not in {"IR", "SAR"}:
        raise CandidateAuditError("sensor_type must be IR or SAR")
    if metadata.get("data_version") != "datasets_r2_inc_train":
        raise CandidateAuditError("candidate metadata must declare datasets_r2_inc_train")
    if saturation.get("status") != "passed":
        raise CandidateAuditError("candidate saturation audit must pass")
    old_score = _score(validation_summary.get("old_class_proxy_map50"), "old_class_proxy_map50")
    new_score = _score(validation_summary.get("new_class_map50"), "new_class_map50")
    latency = metadata.get("training_time_ms")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)) or latency <= 0:
        raise CandidateAuditError("training_time_ms must be a positive number")
    return {
        "candidate_id": candidate_id.strip(),
        "sensor_type": sensor_type,
        "data_version": "datasets_r2_inc_train",
        "selection_stage": "incremental_round_1",
        "selection_split": "val",
        "new_class_map50": new_score,
        "old_class_proxy_map50": old_score,
        "teacher_drift": _score(teacher_drift, "teacher_drift"),
        "update_latency_ms": float(latency),
        "saturation_passed": True,
    }


def build_audit_report(
    *,
    candidate_id: str,
    sensor_type: str,
    metadata: Mapping[str, object],
    class_map50: Mapping[int, float],
    observed_class_ids: set[int],
    teacher_drift: float,
    prediction_counts: Iterable[int],
    max_det: int,
    saturation_policy: Mapping[str, object],
    low_threshold_diagnostic: Mapping[str, object],
) -> dict[str, object]:
    """Build the self-contained R2 audit consumed by candidate selection."""
    validation = summarize_validation_map50(class_map50, observed_class_ids=observed_class_ids)
    saturation = summarize_saturation(prediction_counts, max_det=max_det)
    selection_metric = build_selection_metric(
        candidate_id=candidate_id,
        sensor_type=sensor_type,
        metadata=metadata,
        validation_summary=validation,
        teacher_drift=teacher_drift,
        saturation=saturation,
    )
    return {
        "schema_version": "xa_incremental_candidate_audit_v1",
        "audit_scope": {
            "data_version": "datasets_r2_inc_train",
            "selection_stage": "incremental_round_1",
            "selection_split": "val",
            "official_test_used": False,
        },
        "selection_metric": selection_metric,
        "validation": {
            "class_map50": {str(class_id): _score(score, f"class {class_id} map50")
                            for class_id, score in sorted(class_map50.items())},
            **validation,
        },
        "teacher_drift": {
            "value": selection_metric["teacher_drift"],
            "definition": "mean matched-old prediction drift with unmatched predictions penalized at one",
        },
        "saturation": {
            **saturation,
            "policy": {
                "confidence": _score(saturation_policy.get("confidence"), "saturation confidence"),
                "iou": _score(saturation_policy.get("iou"), "saturation IoU"),
                "max_det": max_det,
            },
        },
        "low_threshold_diagnostic": dict(low_threshold_diagnostic),
    }
