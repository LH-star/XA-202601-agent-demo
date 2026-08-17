"""Regression tests for the frozen-test routing ablation.

The ablation evaluates only decision routes.  It intentionally does not read
YOLO labels or report detection mAP: the current decision_v1 supervision is
the known-sensor expert mapping, so claiming a detection gain would be false.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from common.contracts import (
    DetectionResult,
    FrameMeta,
    ImageInput,
    QualityLevel,
    QualityResult,
    SceneLabel,
    SceneResult,
    SensorType,
    Split,
    StrategyResult,
)


def _item(frame_id: str, sensor: SensorType, *, split: Split = Split.TEST) -> ImageInput:
    return ImageInput(
        meta=FrameMeta(
            frame_id=frame_id,
            image_path=Path(f"{frame_id}.png"),
            label_path=None,
            sensor_type=sensor,
            scene_label=SceneLabel.UNKNOWN,
            split=split,
            width=8,
            height=8,
            sha256=None,
            process_version="raw",
        ),
        image=np.zeros((8, 8), dtype=np.uint8),
    )


class _SceneDouble:
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        return SceneResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            scene_label=SceneLabel.FOREST,
            sensor_type=item.meta.sensor_type,
            scene_confidence=0.8,
            model_version="scene_v1@1.0.0",
        )


class _QualityDouble:
    def assess(self, item: ImageInput, trace_id: str) -> QualityResult:
        return QualityResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            blur_score=0.1,
            contrast_score=0.8,
            noise_score=0.2,
            brightness_score=0.5,
            quality_level=QualityLevel.HIGH,
            model_version="quality_baseline_v1",
        )


class _PolicyDouble:
    def __init__(self, detector_id: str, *, version: str) -> None:
        self.detector_id = detector_id
        self.version = version

    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id=self.detector_id,
            preprocess_ops=("raw",),
            input_size=(640, 512),
            conf_threshold=0.2,
            nms_threshold=0.45,
            fusion_mode="none",
            fallback_used=False,
            strategy_version=self.version,
        )


def test_routing_ablation_uses_test_frames_and_reports_per_policy_routes() -> None:
    from decision.strategy_ablation import evaluate_strategy_routes, summarize_strategy_rows

    rows = evaluate_strategy_routes(
        [_item("ir_frame", SensorType.IR), _item("sar_frame", SensorType.SAR)],
        scene_analyzer=_SceneDouble(),
        quality_estimator=_QualityDouble(),
        planners={
            "rule": _PolicyDouble("det_ir", version="rule_decision_v1"),
            "learned": _PolicyDouble("det_sar", version="decision_v1@1.0.0"),
        },
    )

    assert [(row.policy_id, row.frame_id, row.expected_detector_id, row.requested_detector_id) for row in rows] == [
        ("rule", "ir_frame", "det_ir", "det_ir"),
        ("learned", "ir_frame", "det_ir", "det_sar"),
        ("rule", "sar_frame", "det_sar", "det_ir"),
        ("learned", "sar_frame", "det_sar", "det_sar"),
    ]
    summary = summarize_strategy_rows(rows)
    assert summary == [
        {
            "policy_id": "learned",
            "test_frames": 2,
            "route_accuracy_against_sensor": 0.5,
            "fallback_count": 0,
            "det_ir_requested": 0,
            "det_sar_requested": 2,
            "baseline_requested": 0,
            "mean_conf_threshold": 0.2,
        },
        {
            "policy_id": "rule",
            "test_frames": 2,
            "route_accuracy_against_sensor": 0.5,
            "fallback_count": 0,
            "det_ir_requested": 2,
            "det_sar_requested": 0,
            "baseline_requested": 0,
            "mean_conf_threshold": 0.2,
        },
    ]


def test_routing_ablation_rejects_non_test_frames() -> None:
    from decision.strategy_ablation import evaluate_strategy_routes

    with pytest.raises(ValueError, match="frozen test split"):
        evaluate_strategy_routes(
            [_item("train_frame", SensorType.IR, split=Split.TRAIN)],
            scene_analyzer=_SceneDouble(),
            quality_estimator=_QualityDouble(),
            planners={"rule": _PolicyDouble("det_ir", version="rule_decision_v1")},
        )


def test_routing_ablation_writes_machine_readable_rows_and_honest_scope(tmp_path: Path) -> None:
    from decision.strategy_ablation import (
        evaluate_strategy_routes,
        write_strategy_ablation_outputs,
    )

    rows = evaluate_strategy_routes(
        [_item("ir_frame", SensorType.IR)],
        scene_analyzer=_SceneDouble(),
        quality_estimator=_QualityDouble(),
        planners={"rule": _PolicyDouble("det_ir", version="rule_decision_v1")},
    )
    csv_path = tmp_path / "strategy_ablation.csv"
    metrics_path = tmp_path / "strategy_ablation.json"

    report = write_strategy_ablation_outputs(rows, csv_path=csv_path, metrics_path=metrics_path)

    with csv_path.open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert report["status"] == "routing_ablation_complete"
    assert csv_rows[0]["route_matches_sensor"] == "true"
    assert payload["evaluation_scope"] == "routing_only"
    assert payload["detection_metric"] is None
    assert payload["strategy_versions"] == {"rule": "rule_decision_v1"}
    assert "does not claim a detection mAP improvement" in payload["limitations"]


def test_local_map50_uses_one_to_one_iou_matching_and_101_point_ap() -> None:
    from decision.strategy_ablation import GroundTruthBox, calculate_map50

    targets = {
        "frame_1": (GroundTruthBox(label=0, box=(0.0, 0.0, 10.0, 10.0)),),
        "frame_2": (GroundTruthBox(label=0, box=(0.0, 0.0, 10.0, 10.0)),),
    }
    predictions = {
        "frame_1": DetectionResult(
            frame_id="frame_1",
            trace_id="trace_1",
            boxes=((0.0, 0.0, 10.0, 10.0),),
            scores=(0.9,),
            labels=(0,),
            coordinate_format="xyxy_pixels",
            model_version="det_ir_v1@1.0.0",
            inference_time_ms=1.0,
        ),
        "frame_2": DetectionResult(
            frame_id="frame_2",
            trace_id="trace_2",
            boxes=((20.0, 20.0, 30.0, 30.0), (0.0, 0.0, 10.0, 10.0)),
            scores=(0.95, 0.8),
            labels=(0, 0),
            coordinate_format="xyxy_pixels",
            model_version="det_ir_v1@1.0.0",
            inference_time_ms=1.0,
        ),
    }

    report = calculate_map50(predictions, targets, class_ids=(0,))

    assert report["ground_truth_boxes"] == 2
    assert report["prediction_boxes"] == 3
    assert report["ap50_by_class"] == {"0": pytest.approx(2.0 / 3.0)}
    assert report["map50"] == pytest.approx(2.0 / 3.0)


def test_routed_detection_uses_each_policy_request_without_silent_fallback() -> None:
    from decision.strategy_ablation import evaluate_strategy_routes, run_routed_detections

    item = _item("ir_frame", SensorType.IR)
    rows = evaluate_strategy_routes(
        [item],
        scene_analyzer=_SceneDouble(),
        quality_estimator=_QualityDouble(),
        planners={"rule": _PolicyDouble("det_ir", version="rule_decision_v1")},
    )
    requests = []

    class _DetectorDouble:
        detector_id = "det_ir"

        def detect(self, detected_item, request):
            requests.append((detected_item, request))
            return DetectionResult(
                frame_id=request.frame_id,
                trace_id=request.trace_id,
                boxes=(),
                scores=(),
                labels=(),
                coordinate_format="xyxy_pixels",
                model_version="det_ir_v1@1.0.0",
                inference_time_ms=0.1,
            )

    results = run_routed_detections(
        rows,
        {item.meta.frame_id: item},
        detector_resolver=lambda detector_id: _DetectorDouble(),
    )

    assert set(results) == {"rule"}
    assert requests[0][0] is item
    assert requests[0][1].conf_threshold == 0.2
    assert requests[0][1].trace_id == "strategy_ablation_v1:rule:ir_frame"


def test_strategy_ablation_can_record_local_frozen_test_map50(tmp_path: Path) -> None:
    from decision.strategy_ablation import (
        evaluate_strategy_routes,
        write_strategy_ablation_outputs,
    )

    rows = evaluate_strategy_routes(
        [_item("ir_frame", SensorType.IR)],
        scene_analyzer=_SceneDouble(),
        quality_estimator=_QualityDouble(),
        planners={"rule": _PolicyDouble("det_ir", version="rule_decision_v1")},
    )
    report = write_strategy_ablation_outputs(
        rows,
        csv_path=tmp_path / "rows.csv",
        metrics_path=tmp_path / "metrics.json",
        detection_metrics={
            "rule": {
                "metric": "local_101_point_ap_iou_0.50",
                "map50": 0.5,
                "ground_truth_boxes": 1,
                "prediction_boxes": 1,
            }
        },
    )

    assert report["evaluation_scope"] == "route_and_detection"
    assert report["detection_metric"] == "mAP50"
    assert report["detection_metrics"]["rule"]["map50"] == 0.5
