from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pipeline.v1_controller as v1_controller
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
    SensorResolutionResult,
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
    def __init__(self, calls: list[str], warnings: tuple[str, ...] = ()) -> None:
        self.calls = calls
        self.warnings = warnings

    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        self.calls.append("scene")
        return SceneResult(
            item.meta.frame_id,
            trace_id,
            SceneLabel.AIR,
            SensorType.IR,
            0.9,
            "scene-test-v1",
            self.warnings,
        )


class RecordingQualityEstimator:
    def __init__(self, calls: list[str], warnings: tuple[str, ...] = ()) -> None:
        self.calls = calls
        self.warnings = warnings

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
            self.warnings,
        )


class RecordingDecisionEngine:
    def __init__(self, calls: list[str], warnings: tuple[str, ...] = ()) -> None:
        self.calls = calls
        self.warnings = warnings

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
            self.warnings,
        )


class RecordingDetector:
    detector_id = "det_ir"

    def __init__(self, calls: list[str], warnings: tuple[str, ...] = ()) -> None:
        self.calls = calls
        self.warnings = warnings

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
            self.warnings,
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
    def __init__(self, calls: list[str], warnings: tuple[str, ...] = ()) -> None:
        self.calls = calls
        self.warnings = warnings

    def select(self, item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult:
        self.calls.append("incremental")
        return IncrementalSelectionResult(
            item.meta.frame_id,
            detections.trace_id,
            False,
            "not_selected",
            0.1,
            "selector-test-v1",
            self.warnings,
        )


class RecordingSensorResolver:
    def __init__(self, calls: list[str], sensor_type: SensorType = SensorType.SAR) -> None:
        self.calls = calls
        self.sensor_type = sensor_type

    def resolve(self, item: ImageInput, trace_id: str) -> SensorResolutionResult:
        self.calls.append("sensor")
        assert item.meta.sensor_type is SensorType.UNKNOWN
        return SensorResolutionResult(
            item.meta.frame_id,
            trace_id,
            self.sensor_type,
            0.9,
            "sensor-test-v1",
        )


def make_recording_pipeline(
    preprocessor: Preprocessor | None = None,
    *,
    scene_warnings: tuple[str, ...] = (),
    quality_warnings: tuple[str, ...] = (),
    strategy_warnings: tuple[str, ...] = (),
    detection_warnings: tuple[str, ...] = (),
    selection_warnings: tuple[str, ...] = (),
) -> tuple[V1Pipeline, list[str]]:
    calls: list[str] = []
    detector = RecordingDetector(calls, detection_warnings)
    return (
        V1Pipeline(
            preprocessor=preprocessor or RecordingPreprocessor(calls),
            scene_analyzer=RecordingSceneAnalyzer(calls, scene_warnings),
            quality_estimator=RecordingQualityEstimator(calls, quality_warnings),
            decision_engine=RecordingDecisionEngine(calls, strategy_warnings),
            detector_router=RecordingRouter(calls, detector),
            incremental_selector=RecordingSelector(calls, selection_warnings),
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


def test_v1_pipeline_resolves_unknown_sensor_before_scene_and_records_audit_result():
    calls: list[str] = []

    class SensorAwareScene:
        def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
            calls.append("scene")
            assert item.meta.sensor_type is SensorType.SAR
            return SceneResult(item.meta.frame_id, trace_id, SceneLabel.SEA, SensorType.SAR, 0.9, "scene-test-v1")

    class SensorAwareDecision:
        def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
            calls.append("decision")
            assert scene.sensor_type is SensorType.SAR
            return StrategyResult(scene.frame_id, scene.trace_id, "det_sar", ("raw",), (640, 512), 0.25, 0.45, "none", False, "decision-test-v1")

    class SensorAwareDetector(RecordingDetector):
        detector_id = "det_sar"

    class SensorAwareRouter:
        def resolve(self, detector_id: str) -> SensorAwareDetector:
            calls.append("router")
            assert detector_id == "det_sar"
            return detector

    detector = SensorAwareDetector(calls)
    pipeline = V1Pipeline(
        sensor_resolver=RecordingSensorResolver(calls),
        preprocessor=RecordingPreprocessor(calls),
        scene_analyzer=SensorAwareScene(),
        quality_estimator=RecordingQualityEstimator(calls),
        decision_engine=SensorAwareDecision(),
        detector_router=SensorAwareRouter(),
        incremental_selector=RecordingSelector(calls),
        backend="cpu",
    )
    unknown_item = ImageInput(replace(make_item().meta, sensor_type=SensorType.UNKNOWN), make_item().image)

    result = pipeline.run(unknown_item, trace_id="trace-v1")

    assert calls == ["sensor", "scene", "quality", "decision", "preprocessor", "router", "detector", "incremental"]
    assert unknown_item.meta.sensor_type is SensorType.UNKNOWN
    assert result.scene.sensor_type is SensorType.SAR
    assert result.resolved_detector_id == "det_sar"
    assert result.sensor_resolution is not None
    assert result.sensor_resolution.sensor_type is SensorType.SAR
    assert "sensor_resolution" in result.timing.stage_times_ms
    assert "sensor-test-v1" in result.timing.model_versions


def test_v1_pipeline_does_not_call_sensor_resolver_for_explicit_sensor() -> None:
    pipeline, calls = make_recording_pipeline()

    result = pipeline.run(make_item(), trace_id="trace-v1")

    assert "sensor" not in calls
    assert result.sensor_resolution is None


def test_v1_pipeline_aggregates_nested_warnings_in_stage_order(monkeypatch: pytest.MonkeyPatch):
    pipeline, _ = make_recording_pipeline(
        scene_warnings=("scene_warning", "shared_warning"),
        quality_warnings=("quality_warning", "shared_warning"),
        strategy_warnings=("strategy_warning",),
        detection_warnings=("detection_warning", "shared_warning"),
        selection_warnings=("selection_warning",),
    )
    timing_result_type = v1_controller.DeploymentTimingResult

    def recording_timing_result(**values: object):
        return timing_result_type(**values, warnings=("timing_warning", "shared_warning"))

    monkeypatch.setattr(v1_controller, "DeploymentTimingResult", recording_timing_result)

    result = pipeline.run(make_item(), trace_id="trace-v1")

    assert result.fallback_used is False
    assert result.warnings == (
        "scene_warning",
        "shared_warning",
        "quality_warning",
        "strategy_warning",
        "detection_warning",
        "selection_warning",
        "timing_warning",
    )


def test_v1_pipeline_reference_demo_aggregates_unknown_input_warnings():
    meta = replace(
        make_item().meta,
        sensor_type=SensorType.UNKNOWN,
        scene_label=SceneLabel.UNKNOWN,
        image_path=Path("mystery.png"),
    )
    item = ImageInput(meta, np.zeros((512, 640), dtype=np.uint8))

    result = build_v1_demo_pipeline(class_count=4).run(item, trace_id="trace-warnings")

    assert result.warnings == (
        "unknown_scene",
        "unknown_sensor",
        "quality_baseline",
        "reference_detector",
        "incremental_selection_only",
)


def test_v1_pipeline_warning_merge_returns_empty_tuple_for_empty_groups():
    assert V1Pipeline._merge_warnings((), (), ()) == ()


class BaselineDetector:
    detector_id = "baseline"

    def __init__(self, calls: list[str], warnings: tuple[str, ...] = ()) -> None:
        self.calls = calls
        self.warnings = warnings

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
            self.warnings,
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


class FailingRequestedDetector:
    detector_id = "det_ir"

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        self.calls.append("failing_detector")
        raise BackendUnavailable("det_ir failed")


class DetectFallbackRouter:
    def __init__(
        self,
        calls: list[str],
        requested: FailingRequestedDetector,
        baseline: BaselineDetector,
    ) -> None:
        self.calls = calls
        self.requested = requested
        self.baseline = baseline

    def resolve(self, detector_id: str) -> FailingRequestedDetector | BaselineDetector:
        self.calls.append(f"router:{detector_id}")
        if detector_id == "det_ir":
            return self.requested
        assert detector_id == "baseline"
        return self.baseline


def test_v1_pipeline_appends_detector_fallback_warning_after_nested_warnings():
    calls: list[str] = []
    pipeline = V1Pipeline(
        preprocessor=RecordingPreprocessor(calls),
        scene_analyzer=RecordingSceneAnalyzer(calls, ("scene_warning", "shared_warning")),
        quality_estimator=RecordingQualityEstimator(calls, ("quality_warning", "shared_warning")),
        decision_engine=RecordingDecisionEngine(calls, ("strategy_warning",)),
        detector_router=DetectFallbackRouter(
            calls,
            FailingRequestedDetector(calls),
            BaselineDetector(calls, ("detection_warning", "shared_warning")),
        ),
        incremental_selector=RecordingSelector(calls, ("selection_warning",)),
        default_detector_id="baseline",
    )

    result = pipeline.run(make_item(), trace_id="trace-fallback")

    assert result.fallback_reason == "requested_detector_failed"
    assert result.warnings == (
        "scene_warning",
        "shared_warning",
        "quality_warning",
        "strategy_warning",
        "detection_warning",
        "selection_warning",
        "detector_fallback_used",
    )
    assert result.warnings.count("shared_warning") == 1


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
