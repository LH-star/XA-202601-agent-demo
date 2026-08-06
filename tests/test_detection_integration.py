"""
Integration tests for detection injection into Pipeline.
"""
import pytest
from pathlib import Path
import numpy as np

from detection.yolo_backend import YoloDetector
from pipeline.factory import PipelineComponents, build_pipeline
from scene_understanding.baseline import BaselineSceneAnalyzer
from decision.quality_baseline import BasicQualityEstimator
from decision.rule_based import RuleBasedPlanner
from common.contracts import (
    ImageInput, FrameMeta, SensorType, SceneLabel, Split,
    DetectionRequest, DetectionResult, IncrementalSelectionResult
)


class DummyPreprocessor:
    def process(self, item, ops):
        return item


class DummyIncrementalSelector:
    def select(self, item: ImageInput, detections: DetectionResult):
        return IncrementalSelectionResult(
            frame_id=item.meta.frame_id,
            trace_id=detections.trace_id,
            selected=False,
            reason="test",
            uncertainty_score=0.0,
            selector_version="dummy_v1",
            warnings=()
        )


class EmptyDetector:
    """A minimal detector that returns empty results."""
    def __init__(self, detector_id="baseline"):
        self.detector_id = detector_id

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        return DetectionResult(
            frame_id=item.meta.frame_id,
            trace_id=request.trace_id,
            boxes=(),
            scores=(),
            labels=(),
            coordinate_format="xyxy_pixels",
            model_version="empty_v1",
            inference_time_ms=0.0,
            warnings=()
        )


@pytest.fixture
def ir_detector():
    model_path = Path("artifacts/models/detection/det_ir_v1/model.pt")
    if not model_path.exists():
        pytest.skip(f"Model not found at {model_path}")
    return YoloDetector(
        weights=model_path,
        model_version="v1.0",
        detector_id="det_ir",
        device="cpu"
    )


def test_pipeline_routes_to_det_ir(ir_detector):
    """
    Verify that PipelineComponents correctly routes to det_ir
    and that Router resolves to the actual detector.
    """
    components = PipelineComponents(
        preprocessor=DummyPreprocessor(),
        scene_analyzer=BaselineSceneAnalyzer(),
        quality_estimator=BasicQualityEstimator(),
        decision_engine=RuleBasedPlanner(),
        detectors={
            "baseline": EmptyDetector("baseline"),
            "det_ir": ir_detector,
            "det_sar": EmptyDetector("det_sar"),
        },
        incremental_selector=DummyIncrementalSelector(),
        default_detector_id="baseline",
        backend="cpu",
    )

    pipeline = build_pipeline(components)

    fake_image = np.zeros((640, 640, 3), dtype=np.uint8)
    meta = FrameMeta(
        frame_id="test_pipeline",
        image_path=Path("fake"),
        label_path=Path(""),
        sensor_type=SensorType.IR,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=640,
        height=640,
        sha256=None,
        process_version="v1"
    )
    item = ImageInput(image=fake_image, meta=meta)

    result = pipeline.run(item)

    assert result.requested_detector_id == "det_ir"
    assert result.resolved_detector_id == "det_ir"
    assert result.fallback_used is False
    assert result.fallback_reason is None