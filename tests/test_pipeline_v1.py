from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from common.contracts_v1 import (
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    ImageInput,
    IncrementalSelectionResult,
    QualityLevel,
    QualityResult,
    SceneLabel,
    SceneResult,
    SensorType,
    Split,
    StrategyResult,
)
from common.errors import BackendUnavailable
from common.errors import ContractError
from common.interfaces import Preprocessor
from common.serialization import dumps_json
from pipeline.v1_controller import V1Pipeline
from pipeline.controller import build_v1_demo_pipeline, load_v1_image_input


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


class RecordingPreprocessor:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        self.calls.append("preprocessor")
        assert ops == ("raw",)
        return item


class RecordingSceneAnalyzer:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        self.calls.append("scene")
        return SceneResult(item.meta.frame_id, trace_id, SceneLabel.AIR, SensorType.IR, 0.9, "scene-test-v1")


class RecordingQualityEstimator:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def assess(self, item: ImageInput, trace_id: str) -> QualityResult:
        self.calls.append("quality")
        return QualityResult(
            item.meta.frame_id,
            trace_id,
            0.1,
            0.8,
            0.2,
            0.7,
            QualityLevel.HIGH,
            "quality-test-v1",
        )


class RecordingDecisionEngine:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        self.calls.append("decision")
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
            "decision-test-v1",
        )


class RecordingDetector:
    detector_id = "det_ir"

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        self.calls.append("detector")
        assert request == DetectionRequest(item.meta.frame_id, "trace-v1", (640, 512), 0.25, 0.45)
        return DetectionResult(
            item.meta.frame_id,
            request.trace_id,
            ((10.0, 20.0, 30.0, 40.0),),
            (0.9,),
            (0,),
            "xyxy_pixels",
            "det-ir-test-v1",
            1.0,
        )


class RecordingRouter:
    def __init__(self, calls: list[str], detector: RecordingDetector) -> None:
        self.calls = calls
        self.detector = detector

    def resolve(self, detector_id: str) -> RecordingDetector:
        self.calls.append("router")
        assert detector_id == "det_ir"
        return self.detector


class RecordingSelector:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def select(self, item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult:
        self.calls.append("incremental")
        return IncrementalSelectionResult(
            item.meta.frame_id,
            detections.trace_id,
            False,
            "not_selected",
            0.1,
            "selector-test-v1",
        )


def make_recording_pipeline(preprocessor: Preprocessor | None = None) -> tuple[V1Pipeline, list[str]]:
    calls: list[str] = []
    detector = RecordingDetector(calls)
    return (
        V1Pipeline(
            preprocessor=preprocessor or RecordingPreprocessor(calls),
            scene_analyzer=RecordingSceneAnalyzer(calls),
            quality_estimator=RecordingQualityEstimator(calls),
            decision_engine=RecordingDecisionEngine(calls),
            detector_router=RecordingRouter(calls, detector),
            incremental_selector=RecordingSelector(calls),
            backend="cpu",
        ),
        calls,
    )


def test_v1_pipeline_runs_contract_chain_and_returns_standard_json():
    pipeline, calls = make_recording_pipeline()

    result = pipeline.run(make_item(), trace_id="trace-v1")

    assert calls == ["scene", "quality", "decision", "preprocessor", "router", "detector", "incremental"]
    assert result.requested_detector_id == "det_ir"
    assert result.resolved_detector_id == "det_ir"
    assert result.fallback_used is False
    assert result.fallback_reason is None
    assert result.detections.coordinate_format == "xyxy_pixels"
    assert set(result.timing.stage_times_ms) == {
        "scene",
        "quality",
        "decision",
        "preprocessing",
        "routing",
        "detection",
        "incremental",
    }
    payload = dumps_json(result)
    assert '"contract_version": "1.0"' in payload
    assert '"trace_id": "trace-v1"' in payload


class BaselineDetector:
    detector_id = "baseline"

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        self.calls.append("baseline_detector")
        return DetectionResult(
            item.meta.frame_id,
            request.trace_id,
            (),
            (),
            (),
            "xyxy_pixels",
            "baseline-test-v1",
            1.0,
        )


class UnavailableRequestedRouter:
    def __init__(self, calls: list[str], baseline: BaselineDetector) -> None:
        self.calls = calls
        self.baseline = baseline

    def resolve(self, detector_id: str) -> BaselineDetector:
        self.calls.append(f"router:{detector_id}")
        if detector_id == "det_ir":
            raise BackendUnavailable("det_ir is unavailable")
        assert detector_id == "baseline"
        return self.baseline


def test_v1_pipeline_records_router_fallback_result():
    calls: list[str] = []
    baseline = BaselineDetector(calls)
    pipeline = V1Pipeline(
        preprocessor=RecordingPreprocessor(calls),
        scene_analyzer=RecordingSceneAnalyzer(calls),
        quality_estimator=RecordingQualityEstimator(calls),
        decision_engine=RecordingDecisionEngine(calls),
        detector_router=UnavailableRequestedRouter(calls, baseline),
        incremental_selector=RecordingSelector(calls),
        default_detector_id="baseline",
    )

    result = pipeline.run(make_item(), trace_id="trace-fallback")

    assert result.requested_detector_id == "det_ir"
    assert result.resolved_detector_id == "baseline"
    assert result.fallback_used is True
    assert result.fallback_reason == "requested_detector_unavailable"
    assert result.warnings == ("router_fallback_used",)
    assert calls == [
        "scene",
        "quality",
        "decision",
        "preprocessor",
        "router:det_ir",
        "router:baseline",
        "baseline_detector",
        "incremental",
    ]


class MetaReplacingPreprocessor:
    def __init__(self, **meta_changes: object) -> None:
        self.meta_changes = meta_changes

    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        changed_meta = replace(item.meta, **self.meta_changes)
        changed_image = np.ones_like(item.image)
        return ImageInput(changed_meta, changed_image)


@pytest.mark.parametrize(
    ("field_name", "replacement"),
    (
        ("frame_id", "ir_air_000002"),
        ("image_path", Path("other.png")),
        ("label_path", Path("sample.txt")),
        ("sensor_type", SensorType.SAR),
        ("scene_label", SceneLabel.SEA),
        ("split", Split.TRAIN),
        ("width", 320),
        ("height", 256),
        ("sha256", "a" * 64),
        ("process_version", "normalized-v1"),
    ),
)
def test_v1_pipeline_rejects_preprocessor_metadata_change(field_name: str, replacement: object):
    pipeline, _ = make_recording_pipeline(MetaReplacingPreprocessor(**{field_name: replacement}))

    with pytest.raises(ContractError, match="preserve FrameMeta identity"):
        pipeline.run(make_item(), trace_id="trace-v1")


def test_v1_pipeline_accepts_equal_metadata_with_changed_image_pixels():
    pipeline, calls = make_recording_pipeline(MetaReplacingPreprocessor())

    pipeline.run(make_item(), trace_id="trace-v1")

    assert "detector" in calls


def test_reference_v1_factory_runs_on_a_real_image(tmp_path: Path):
    from PIL import Image

    image_path = tmp_path / "sar_r1_base_sea_000001.png"
    image = np.zeros((512, 640), dtype=np.uint8)
    image[100:220, 200:300] = 230
    Image.fromarray(image).save(image_path)

    item = load_v1_image_input(image_path)
    result = build_v1_demo_pipeline(class_count=4).run(item, trace_id="trace-reference")

    assert result.scene.sensor_type is SensorType.SAR
    assert result.scene.scene_label is SceneLabel.SEA
    assert result.requested_detector_id == "det_sar"
    assert result.resolved_detector_id == "det_sar"
    assert result.incremental_selection.selector_version == "incremental_buffer_v1"
    assert '"frame_id": "sar_r1_base_sea_000001"' in dumps_json(result)
