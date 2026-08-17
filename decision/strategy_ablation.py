"""Frozen-test routing ablation for the decision layer.

This evaluates the *route* requested by a fixed strategy.  It deliberately
does not inspect YOLO labels, invoke a detector, or calculate mAP: decision_v1
is initially supervised by the known sensor-to-expert relationship, so a
detection-improvement claim would require a later train/validation-derived
strategy experiment.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from common.contracts import DetectionRequest, DetectionResult, ImageInput, SensorType, Split
from common.errors import ContractError
from common.interfaces import DecisionEngine, Detector, QualityEstimator, SceneAnalyzer


_EXPECTED_DETECTOR_BY_SENSOR = {
    SensorType.IR: "det_ir",
    SensorType.SAR: "det_sar",
    SensorType.UNKNOWN: "baseline",
}
_CSV_FIELDS = (
    "policy_id",
    "strategy_version",
    "frame_id",
    "sensor_type",
    "scene_prediction",
    "expected_detector_id",
    "requested_detector_id",
    "route_matches_sensor",
    "fallback_used",
    "conf_threshold",
    "nms_threshold",
)


@dataclass(frozen=True, slots=True)
class StrategyAblationRow:
    """One policy decision for one frame from the canonical test split."""

    policy_id: str
    strategy_version: str
    frame_id: str
    sensor_type: str
    scene_prediction: str
    expected_detector_id: str
    requested_detector_id: str
    route_matches_sensor: bool
    fallback_used: bool
    conf_threshold: float
    nms_threshold: float


@dataclass(frozen=True, slots=True)
class GroundTruthBox:
    """A single original-image-pixel target used only for frozen-test scoring."""

    label: int
    box: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if isinstance(self.label, bool) or not isinstance(self.label, int) or self.label < 0:
            raise ValueError("ground-truth label must be a non-negative integer")
        if not isinstance(self.box, tuple) or len(self.box) != 4:
            raise ValueError("ground-truth box must be an xyxy tuple")
        if not all(math.isfinite(value) for value in self.box):
            raise ValueError("ground-truth box values must be finite")
        x1, y1, x2, y2 = self.box
        if x2 <= x1 or y2 <= y1:
            raise ValueError("ground-truth box must have positive area")


def _require_policy_id(policy_id: object) -> str:
    if not isinstance(policy_id, str) or not policy_id.strip():
        raise ValueError("policy IDs must be non-empty strings")
    return policy_id.strip()


def _require_result_identity(
    *,
    item: ImageInput,
    trace_id: str,
    result: object,
    result_name: str,
) -> None:
    if getattr(result, "frame_id", None) != item.meta.frame_id:
        raise ContractError(f"{result_name} frame_id must match ImageInput.meta.frame_id")
    if getattr(result, "trace_id", None) != trace_id:
        raise ContractError(f"{result_name} trace_id must match the ablation trace_id")


def evaluate_strategy_routes(
    items: Iterable[ImageInput],
    *,
    scene_analyzer: SceneAnalyzer,
    quality_estimator: QualityEstimator,
    planners: Mapping[str, DecisionEngine],
) -> list[StrategyAblationRow]:
    """Evaluate fixed planners once on canonical test inputs.

    Scene and quality are computed once per frame and shared by all planners.
    That keeps the comparison focused on decision policy rather than changing
    upstream inputs.  ``FrameMeta.sensor_type`` is accepted as trusted capture
    metadata solely to audit expert-route agreement; no filename or scene
    truth is used.
    """
    if not planners:
        raise ValueError("at least one planner is required")
    normalized_planners = [(_require_policy_id(policy_id), planner) for policy_id, planner in planners.items()]
    if len({policy_id for policy_id, _ in normalized_planners}) != len(normalized_planners):
        raise ValueError("policy IDs must be unique")

    rows: list[StrategyAblationRow] = []
    for item in items:
        if not isinstance(item, ImageInput):
            raise ContractError("strategy ablation items must be ImageInput instances")
        if item.meta.split is not Split.TEST:
            raise ValueError("strategy ablation only accepts the frozen test split")

        trace_id = f"strategy_ablation_v1:{item.meta.frame_id}"
        scene = scene_analyzer.analyze(item, trace_id)
        _require_result_identity(
            item=item,
            trace_id=trace_id,
            result=scene,
            result_name="scene result",
        )
        quality = quality_estimator.assess(item, trace_id)
        _require_result_identity(
            item=item,
            trace_id=trace_id,
            result=quality,
            result_name="quality result",
        )
        expected_detector_id = _EXPECTED_DETECTOR_BY_SENSOR[item.meta.sensor_type]

        for policy_id, planner in normalized_planners:
            strategy = planner.plan(scene, quality)
            _require_result_identity(
                item=item,
                trace_id=trace_id,
                result=strategy,
                result_name="strategy result",
            )
            rows.append(
                StrategyAblationRow(
                    policy_id=policy_id,
                    strategy_version=strategy.strategy_version,
                    frame_id=item.meta.frame_id,
                    sensor_type=item.meta.sensor_type.value,
                    scene_prediction=scene.scene_label.value,
                    expected_detector_id=expected_detector_id,
                    requested_detector_id=strategy.detector_id,
                    route_matches_sensor=strategy.detector_id == expected_detector_id,
                    fallback_used=strategy.fallback_used,
                    conf_threshold=strategy.conf_threshold,
                    nms_threshold=strategy.nms_threshold,
                )
            )
    if not rows:
        raise ValueError("strategy ablation requires at least one test frame")
    return rows


def summarize_strategy_rows(rows: Iterable[StrategyAblationRow]) -> list[dict[str, object]]:
    """Return deterministic, route-only summaries sorted by policy ID."""
    grouped: dict[str, list[StrategyAblationRow]] = {}
    for row in rows:
        if not isinstance(row, StrategyAblationRow):
            raise TypeError("rows must contain StrategyAblationRow values")
        grouped.setdefault(row.policy_id, []).append(row)
    if not grouped:
        raise ValueError("strategy ablation requires at least one row")

    summaries: list[dict[str, object]] = []
    for policy_id in sorted(grouped):
        policy_rows = grouped[policy_id]
        count = len(policy_rows)
        summaries.append(
            {
                "policy_id": policy_id,
                "test_frames": count,
                "route_accuracy_against_sensor": sum(
                    row.route_matches_sensor for row in policy_rows
                )
                / count,
                "fallback_count": sum(row.fallback_used for row in policy_rows),
                "det_ir_requested": sum(row.requested_detector_id == "det_ir" for row in policy_rows),
                "det_sar_requested": sum(row.requested_detector_id == "det_sar" for row in policy_rows),
                "baseline_requested": sum(row.requested_detector_id == "baseline" for row in policy_rows),
                "mean_conf_threshold": round(
                    sum(row.conf_threshold for row in policy_rows) / count,
                    6,
                ),
            }
        )
    return summaries


def _iou_xyxy(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    denominator = first_area + second_area - intersection
    return 0.0 if denominator <= 0.0 else intersection / denominator


def _ap_from_ranked_matches(matches: list[bool], ground_truth_count: int) -> float:
    if ground_truth_count <= 0:
        raise ValueError("AP requires at least one ground-truth box")
    if not matches:
        return 0.0
    true_positive = np.asarray(matches, dtype=np.float64)
    false_positive = 1.0 - true_positive
    recalls = np.cumsum(true_positive) / ground_truth_count
    precisions = np.cumsum(true_positive) / np.maximum(np.cumsum(true_positive + false_positive), 1.0)
    interpolated_precision = []
    for recall_level in np.linspace(0.0, 1.0, 101):
        eligible_precision = precisions[recalls >= recall_level]
        interpolated_precision.append(
            float(eligible_precision.max()) if eligible_precision.size else 0.0
        )
    return float(np.mean(interpolated_precision))


def calculate_map50(
    predictions: Mapping[str, DetectionResult],
    targets: Mapping[str, tuple[GroundTruthBox, ...]],
    *,
    class_ids: Iterable[int],
) -> dict[str, object]:
    """Compute deterministic, local 101-point AP at IoU=0.50.

    This implementation exists for an apples-to-apples policy comparison after
    all models and thresholds are frozen.  It is not substituted for the
    detector owner's native Ultralytics mAP report.
    """
    normalized_class_ids = tuple(class_ids)
    if not normalized_class_ids or len(set(normalized_class_ids)) != len(normalized_class_ids):
        raise ValueError("class_ids must be a non-empty set of unique class IDs")
    if any(isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0 for class_id in normalized_class_ids):
        raise ValueError("class_ids must contain non-negative integers")
    expected_classes = set(normalized_class_ids)
    if set(predictions) != set(targets):
        raise ValueError("prediction and target frame IDs must match exactly")

    ground_truth_count = 0
    prediction_count = 0
    for frame_id, boxes in targets.items():
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("target frame IDs must be non-empty strings")
        for target in boxes:
            if not isinstance(target, GroundTruthBox):
                raise TypeError("targets must contain GroundTruthBox values")
            if target.label not in expected_classes:
                raise ValueError(f"target class {target.label} is not declared")
            ground_truth_count += 1
    for frame_id, detection in predictions.items():
        if not isinstance(detection, DetectionResult):
            raise TypeError("predictions must contain DetectionResult values")
        if detection.frame_id != frame_id:
            raise ValueError("detection frame_id must match its prediction key")
        if any(label not in expected_classes for label in detection.labels):
            raise ValueError("prediction contains a class outside class_ids")
        prediction_count += len(detection.boxes)

    ap50_by_class: dict[str, float] = {}
    classes_with_ground_truth: list[int] = []
    for class_id in normalized_class_ids:
        class_targets = {
            frame_id: [target.box for target in targets[frame_id] if target.label == class_id]
            for frame_id in sorted(targets)
        }
        class_target_count = sum(len(boxes) for boxes in class_targets.values())
        if class_target_count == 0:
            continue
        classes_with_ground_truth.append(class_id)
        matched = {
            frame_id: [False] * len(boxes)
            for frame_id, boxes in class_targets.items()
        }
        ranked_predictions: list[tuple[float, str, int, tuple[float, float, float, float]]] = []
        for frame_id in sorted(predictions):
            detection = predictions[frame_id]
            for index, (box, score, label) in enumerate(
                zip(detection.boxes, detection.scores, detection.labels)
            ):
                if label == class_id:
                    ranked_predictions.append((score, frame_id, index, box))
        ranked_predictions.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))

        matches: list[bool] = []
        for _, frame_id, _, predicted_box in ranked_predictions:
            best_index = -1
            best_iou = 0.0
            for target_index, target_box in enumerate(class_targets[frame_id]):
                if matched[frame_id][target_index]:
                    continue
                overlap = _iou_xyxy(predicted_box, target_box)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = target_index
            is_true_positive = best_index >= 0 and best_iou >= 0.5
            if is_true_positive:
                matched[frame_id][best_index] = True
            matches.append(is_true_positive)
        ap50_by_class[str(class_id)] = _ap_from_ranked_matches(matches, class_target_count)

    if not classes_with_ground_truth:
        raise ValueError("mAP50 requires at least one ground-truth class")
    return {
        "metric": "local_101_point_ap_iou_0.50",
        "map50": float(np.mean([ap50_by_class[str(class_id)] for class_id in classes_with_ground_truth])),
        "ap50_by_class": ap50_by_class,
        "ground_truth_boxes": ground_truth_count,
        "prediction_boxes": prediction_count,
        "classes_with_ground_truth": classes_with_ground_truth,
    }


def run_routed_detections(
    rows: Iterable[StrategyAblationRow],
    items_by_frame: Mapping[str, ImageInput],
    *,
    detector_resolver: Callable[[str], Detector],
) -> dict[str, dict[str, DetectionResult]]:
    """Run the exact frozen policy requests through the registered detector.

    A missing detector is a hard failure rather than a silent fallback, because
    the comparison must use the requested formal expert and its fixed weights.
    """
    results: dict[str, dict[str, DetectionResult]] = {}
    for row in rows:
        item = items_by_frame.get(row.frame_id)
        if item is None:
            raise ValueError(f"strategy row references an unknown frame: {row.frame_id}")
        if row.policy_id in results and row.frame_id in results[row.policy_id]:
            raise ValueError("each policy may evaluate a frame only once")
        trace_id = f"strategy_ablation_v1:{row.policy_id}:{row.frame_id}"
        request = DetectionRequest(
            frame_id=row.frame_id,
            trace_id=trace_id,
            input_size=(item.meta.width, item.meta.height),
            conf_threshold=row.conf_threshold,
            nms_threshold=row.nms_threshold,
        )
        detection = detector_resolver(row.requested_detector_id).detect(item, request)
        if detection.frame_id != row.frame_id or detection.trace_id != trace_id:
            raise ContractError("detection result identity must match the ablation request")
        results.setdefault(row.policy_id, {})[row.frame_id] = detection
    if not results:
        raise ValueError("strategy ablation requires at least one route row")
    return results


def write_strategy_ablation_outputs(
    rows: Iterable[StrategyAblationRow],
    *,
    csv_path: str | Path,
    metrics_path: str | Path,
    detection_metrics: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Write an auditable CSV and an optional frozen-test mAP50 summary."""
    materialized_rows = list(rows)
    summary = summarize_strategy_rows(materialized_rows)
    strategy_versions: dict[str, str] = {}
    for row in materialized_rows:
        prior_version = strategy_versions.setdefault(row.policy_id, row.strategy_version)
        if prior_version != row.strategy_version:
            raise ValueError(
                f"policy {row.policy_id!r} produced more than one strategy_version"
            )
    resolved_csv = Path(csv_path).resolve()
    resolved_metrics = Path(metrics_path).resolve()
    for path in (resolved_csv, resolved_metrics):
        path.parent.mkdir(parents=True, exist_ok=True)

    with resolved_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row in materialized_rows:
            serialized = asdict(row)
            serialized["route_matches_sensor"] = str(row.route_matches_sensor).lower()
            serialized["fallback_used"] = str(row.fallback_used).lower()
            serialized["conf_threshold"] = f"{row.conf_threshold:.6f}"
            serialized["nms_threshold"] = f"{row.nms_threshold:.6f}"
            writer.writerow(serialized)

    policy_ids = {entry["policy_id"] for entry in summary}
    if detection_metrics is not None and set(detection_metrics) != policy_ids:
        raise ValueError("detection_metrics policy IDs must match the route summary")
    report: dict[str, object] = {
        "status": "routing_ablation_complete",
        "evaluation_scope": "route_and_detection" if detection_metrics is not None else "routing_only",
        "evaluation_split": "test",
        "row_count": len(materialized_rows),
        "strategy_versions": strategy_versions,
        "summary": summary,
        "detection_metric": "mAP50" if detection_metrics is not None else None,
    }
    if detection_metrics is None:
        report["limitations"] = (
            "This routing-only ablation does not invoke a detector or read YOLO labels; "
            "it does not claim a detection mAP improvement."
        )
    else:
        report["detection_metrics"] = dict(detection_metrics)
        report["limitations"] = (
            "mAP50 is a local 101-point IoU=0.50 comparison after model and threshold freeze; "
            "it is not a replacement for the detector owner's native benchmark report."
        )
    resolved_metrics.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
