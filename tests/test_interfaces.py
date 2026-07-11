from pathlib import Path

import numpy as np

from common.contracts_v1 import (
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    ImageInput,
    IncrementalEvaluationResult,
    IncrementalSelectionResult,
    QualityLevel,
    QualityResult,
    SceneLabel,
    SceneResult,
    SensorType,
    Split,
    StrategyResult,
)
from common.interfaces import (
    DecisionEngine,
    Detector,
    DetectorRouter,
    IncrementalEvaluator,
    IncrementalSelector,
    Preprocessor,
    QualityEstimator,
    SceneAnalyzer,
)


def make_item() -> ImageInput:
    return ImageInput(
        meta=FrameMeta(
            frame_id="ir_air_000001",
            image_path=Path("sample.png"),
            label_path=None,
            sensor_type=SensorType.IR,
            scene_label=SceneLabel.AIR,
            split=Split.TEST,
            width=640,
            height=512,
            sha256=None,
            process_version="raw",
        ),
        image=np.zeros((512, 640), dtype=np.uint8),
    )


class FakePreprocessor:
    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        assert ops == ("raw",)
        return item


class FakeSceneAnalyzer:
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        return SceneResult(item.meta.frame_id, trace_id, SceneLabel.AIR, SensorType.IR, 0.9, "scene-v1")


class FakeQualityEstimator:
    def assess(self, item: ImageInput, trace_id: str) -> QualityResult:
        return QualityResult(item.meta.frame_id, trace_id, 0.1, 0.8, 0.2, 0.7, QualityLevel.HIGH, "quality-v1")


class FakeDecisionEngine:
    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        return StrategyResult(
            scene.frame_id,
            scene.trace_id,
            "det_ir",
            ("raw",),
            (640, 512),
            0.25,
            0.45,
            "none",
            False,
            "decision-v1",
        )


class FakeDetector:
    detector_id = "det_ir"

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        assert isinstance(request, DetectionRequest)
        return DetectionResult(
            item.meta.frame_id,
            request.trace_id,
            (),
            (),
            (),
            "xyxy_pixels",
            "det-ir-v1",
            1.0,
        )


class FakeRouter:
    def __init__(self, detector: FakeDetector) -> None:
        self.detector = detector

    def resolve(self, detector_id: str) -> FakeDetector:
        assert detector_id == "det_ir"
        return self.detector


class FakeSelector:
    def select(self, item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult:
        return IncrementalSelectionResult(item.meta.frame_id, detections.trace_id, False, "not_selected", 0.1, "selector-v1")


class FakeEvaluator:
    def evaluate(
        self,
        base_model_version: str,
        candidate_model_version: str,
        stage: str,
    ) -> IncrementalEvaluationResult:
        return IncrementalEvaluationResult(
            "evaluation-1",
            stage,
            base_model_version,
            candidate_model_version,
            "replay",
            0.5,
            0.5,
            1.0,
            0.5,
            10.0,
            False,
            "not_promoted",
        )


def test_fake_implementations_satisfy_contract_protocols():
    detector = FakeDetector()
    implementations = (
        (FakePreprocessor(), Preprocessor),
        (FakeSceneAnalyzer(), SceneAnalyzer),
        (FakeQualityEstimator(), QualityEstimator),
        (FakeDecisionEngine(), DecisionEngine),
        (detector, Detector),
        (FakeRouter(detector), DetectorRouter),
        (FakeSelector(), IncrementalSelector),
        (FakeEvaluator(), IncrementalEvaluator),
    )

    assert all(isinstance(instance, protocol) for instance, protocol in implementations)


def test_protocol_fakes_exchange_only_contract_types():
    item = make_item()
    trace_id = "trace-1"
    scene = FakeSceneAnalyzer().analyze(item, trace_id)
    quality = FakeQualityEstimator().assess(item, trace_id)
    strategy = FakeDecisionEngine().plan(scene, quality)
    processed = FakePreprocessor().process(item, strategy.preprocess_ops)
    detector = FakeRouter(FakeDetector()).resolve(strategy.detector_id)
    detections = detector.detect(
        processed,
        DetectionRequest(item.meta.frame_id, trace_id, strategy.input_size, strategy.conf_threshold, strategy.nms_threshold),
    )
    selection = FakeSelector().select(item, detections)
    evaluation = FakeEvaluator().evaluate("det-ir-v1", "det-ir-v2", "incremental_round_1")

    assert detector.detector_id == "det_ir"
    assert selection.frame_id == item.meta.frame_id
    assert evaluation.evaluation_id == "evaluation-1"
