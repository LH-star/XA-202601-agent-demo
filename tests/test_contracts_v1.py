from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from common.contracts_v1 import (
    CONTRACT_VERSION,
    DeploymentBenchmarkResult,
    DeploymentTimingResult,
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    ImageInput,
    IncrementalEvaluationResult,
    IncrementalSelectionResult,
    PipelineResult,
    QualityLevel,
    QualityResult,
    SceneDescriptionResult,
    SceneLabel,
    SceneResult,
    SensorType,
    Split,
    StrategyResult,
    calculate_krr,
)
from common.errors import ContractError


def make_meta(**overrides) -> FrameMeta:
    values = {
        "frame_id": "ir_air_000001",
        "image_path": Path("artifacts/images/ir_air_000001.png"),
        "label_path": None,
        "sensor_type": SensorType.IR,
        "scene_label": SceneLabel.AIR,
        "split": Split.TEST,
        "width": 640,
        "height": 512,
        "sha256": "a" * 64,
        "process_version": "raw",
    }
    values.update(overrides)
    return FrameMeta(**values)


def test_public_enum_values_are_stable():
    assert CONTRACT_VERSION == "1.0"
    assert SensorType.IR.value == "IR"
    assert SceneLabel.FOREST.value == "forest"
    assert Split.INCREMENTAL.value == "incremental"
    assert QualityLevel.HIGH.value == "high"


def test_frame_meta_rejects_invalid_dimensions_and_sha256():
    with pytest.raises(ContractError, match="width"):
        make_meta(width=0)
    with pytest.raises(ContractError, match="sha256"):
        make_meta(sha256="not-a-hash")


def test_image_input_accepts_only_two_or_three_dimensional_arrays():
    meta = make_meta()
    assert ImageInput(meta=meta, image=np.zeros((4, 4), dtype=np.uint8)).meta == meta
    assert ImageInput(meta=meta, image=np.zeros((4, 4, 3), dtype=np.uint8)).meta == meta

    with pytest.raises(ContractError, match="2D or 3D"):
        ImageInput(meta=meta, image=np.zeros((4,), dtype=np.uint8))


@pytest.mark.parametrize("warnings", [("unknown_scene", "unknown_scene"), ("Unknown scene",), ("空 ",)])
def test_scene_result_rejects_invalid_warning_codes(warnings):
    with pytest.raises(ContractError, match="warnings"):
        SceneResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            scene_label=SceneLabel.AIR,
            sensor_type=SensorType.IR,
            scene_confidence=0.9,
            model_version="scene-v1",
            warnings=warnings,
        )


def test_scene_and_quality_results_validate_unit_scores():
    scene = SceneResult(
        frame_id="ir_air_000001",
        trace_id="trace-1",
        scene_label=SceneLabel.AIR,
        sensor_type=SensorType.IR,
        scene_confidence=0.9,
        model_version="scene-v1",
        warnings=("unknown_scene",),
    )
    assert scene.contract_version == CONTRACT_VERSION

    quality = QualityResult(
        frame_id="ir_air_000001",
        trace_id="trace-1",
        blur_score=0.1,
        contrast_score=0.8,
        noise_score=0.2,
        brightness_score=0.7,
        quality_level=QualityLevel.HIGH,
        model_version="quality-v1",
    )
    assert quality.quality_level is QualityLevel.HIGH

    with pytest.raises(ContractError, match="noise_score"):
        QualityResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            blur_score=0.1,
            contrast_score=0.8,
            noise_score=1.1,
            brightness_score=0.7,
            quality_level=QualityLevel.HIGH,
            model_version="quality-v1",
        )


def test_scene_description_contract_requires_unknown_weather():
    values = {
        "frame_id": "ir_air_000001",
        "trace_id": "trace-1",
        "scene_label": SceneLabel.AIR,
        "sensor_type": SensorType.IR,
        "scene_confidence": 0.9,
        "quality_level": QualityLevel.HIGH,
        "blur_score": 0.1,
        "contrast_score": 0.8,
        "noise_score": 0.2,
        "brightness_score": 0.7,
        "weather": "unknown",
        "description": (
            "scene=air; sensor=IR; scene_confidence=0.900000; quality=high; "
            "blur=0.100000; contrast=0.800000; noise=0.200000; "
            "brightness=0.700000; weather=unknown"
        ),
        "scene_model_version": "scene-v1",
        "quality_model_version": "quality-v1",
    }

    result = SceneDescriptionResult(**values)
    assert result.weather == "unknown"

    values["weather"] = "rain"
    with pytest.raises(ContractError, match="weather must be unknown"):
        SceneDescriptionResult(**values)


def test_scene_description_contract_rejects_text_inconsistent_with_structured_fields():
    with pytest.raises(ContractError, match="description must match"):
        SceneDescriptionResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            scene_label=SceneLabel.AIR,
            sensor_type=SensorType.IR,
            scene_confidence=0.9,
            quality_level=QualityLevel.HIGH,
            blur_score=0.1,
            contrast_score=0.8,
            noise_score=0.2,
            brightness_score=0.7,
            weather="unknown",
            description="scene=sea; sensor=IR; weather=sunny",
            scene_model_version="scene-v1",
            quality_model_version="quality-v1",
        )


@pytest.mark.parametrize(
    "scene_confidence",
    [
        pytest.param("0.5", id="numeric-string"),
        pytest.param(Decimal("0.5"), id="decimal"),
        pytest.param(object(), id="object"),
        pytest.param(True, id="true"),
        pytest.param(False, id="false"),
        pytest.param(np.bool_(True), id="numpy-bool"),
        pytest.param(complex(0.5, 0.0), id="complex"),
        pytest.param(np.complex64(0.5), id="numpy-complex64"),
        pytest.param(np.complex128(0.5), id="numpy-complex128"),
    ],
)
def test_scene_result_rejects_non_real_numeric_types(scene_confidence):
    with pytest.raises(ContractError, match="^scene_confidence must be numeric$"):
        SceneResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            scene_label=SceneLabel.AIR,
            sensor_type=SensorType.IR,
            scene_confidence=scene_confidence,
            model_version="scene-v1",
        )


@pytest.mark.parametrize(
    "scene_confidence",
    [
        pytest.param(0, id="int"),
        pytest.param(0.5, id="float"),
        pytest.param(np.float32(0.5), id="numpy-float32"),
        pytest.param(np.float64(0.5), id="numpy-float64"),
        pytest.param(np.int32(1), id="numpy-int32"),
        pytest.param(np.int64(1), id="numpy-int64"),
    ],
)
def test_scene_result_accepts_real_numeric_scalar_types(scene_confidence):
    result = SceneResult(
        frame_id="ir_air_000001",
        trace_id="trace-1",
        scene_label=SceneLabel.AIR,
        sensor_type=SensorType.IR,
        scene_confidence=scene_confidence,
        model_version="scene-v1",
    )

    assert result.scene_confidence == scene_confidence


@pytest.mark.parametrize(
    ("scene_confidence", "message"),
    [
        pytest.param(float("nan"), "must be finite", id="nan"),
        pytest.param(float("inf"), "must be finite", id="positive-infinity"),
        pytest.param(float("-inf"), "must be finite", id="negative-infinity"),
        pytest.param(-0.1, "must be >= 0.0", id="below-minimum"),
        pytest.param(1.1, "must be <= 1.0", id="above-maximum"),
        pytest.param(10**1000, "must be <= 1.0", id="huge-int-above-maximum"),
    ],
)
def test_scene_result_preserves_finite_and_range_errors(scene_confidence, message):
    with pytest.raises(ContractError, match=f"scene_confidence {message}"):
        SceneResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            scene_label=SceneLabel.AIR,
            sensor_type=SensorType.IR,
            scene_confidence=scene_confidence,
            model_version="scene-v1",
        )


def make_scene(*, trace_id="trace-1") -> SceneResult:
    return SceneResult(
        frame_id="ir_air_000001",
        trace_id=trace_id,
        scene_label=SceneLabel.AIR,
        sensor_type=SensorType.IR,
        scene_confidence=0.9,
        model_version="scene-v1",
    )


def make_quality(*, trace_id="trace-1") -> QualityResult:
    return QualityResult(
        frame_id="ir_air_000001",
        trace_id=trace_id,
        blur_score=0.1,
        contrast_score=0.8,
        noise_score=0.2,
        brightness_score=0.7,
        quality_level=QualityLevel.HIGH,
        model_version="quality-v1",
    )


def make_strategy(*, trace_id="trace-1") -> StrategyResult:
    return StrategyResult(
        frame_id="ir_air_000001",
        trace_id=trace_id,
        detector_id="det_ir",
        preprocess_ops=("raw",),
        input_size=(640, 512),
        conf_threshold=0.25,
        nms_threshold=0.45,
        fusion_mode="none",
        fallback_used=False,
        strategy_version="decision-v1",
    )


def make_detection(*, trace_id="trace-1") -> DetectionResult:
    return DetectionResult(
        frame_id="ir_air_000001",
        trace_id=trace_id,
        boxes=((10.0, 20.0, 30.0, 40.0),),
        scores=(0.9,),
        labels=(0,),
        coordinate_format="xyxy_pixels",
        model_version="det-ir-v1",
        inference_time_ms=12.5,
    )


def make_selection(*, trace_id="trace-1") -> IncrementalSelectionResult:
    return IncrementalSelectionResult(
        frame_id="ir_air_000001",
        trace_id=trace_id,
        selected=True,
        reason="low_confidence",
        uncertainty_score=0.6,
        selector_version="selector-v1",
    )


def make_evaluation(**overrides) -> IncrementalEvaluationResult:
    values = {
        "evaluation_id": "eval-1",
        "stage": "incremental_round_1",
        "base_model_version": "det-ir-v1",
        "candidate_model_version": "det-ir-r1",
        "method": "replay_kd",
        "old_map_before": 0.5,
        "old_map_after": 0.49,
        "krr": 0.98,
        "new_map": 0.6,
        "update_time_ms": 1250.0,
        "promoted": True,
        "rejection_reason": None,
    }
    values.update(overrides)
    return IncrementalEvaluationResult(**values)


def make_timing(*, trace_id="trace-1") -> DeploymentTimingResult:
    return DeploymentTimingResult(
        frame_id="ir_air_000001",
        trace_id=trace_id,
        backend="cpu",
        model_versions=("scene-v1", "det-ir-v1"),
        stage_times_ms={"scene": 2.0, "detection": 12.5},
        total_time_ms=15.0,
    )


def test_strategy_and_detection_request_validate_detector_parameters():
    strategy = make_strategy()
    request = DetectionRequest(
        frame_id=strategy.frame_id,
        trace_id=strategy.trace_id,
        input_size=strategy.input_size,
        conf_threshold=strategy.conf_threshold,
        nms_threshold=strategy.nms_threshold,
    )

    assert request.input_size == (640, 512)

    with pytest.raises(ContractError, match="conf_threshold"):
        DetectionRequest(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            input_size=(640, 512),
            conf_threshold=1.1,
            nms_threshold=0.45,
        )


def test_detection_result_requires_aligned_original_coordinate_tuples():
    assert make_detection().coordinate_format == "xyxy_pixels"

    with pytest.raises(ContractError, match="box"):
        DetectionResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            boxes=((1.0, 2.0, 3.0),),
            scores=(0.9,),
            labels=(0,),
            coordinate_format="xyxy_pixels",
            model_version="det-ir-v1",
            inference_time_ms=1.0,
        )


def test_incremental_results_keep_online_and_offline_identity_separate():
    assert make_selection().selected is True

    evaluation = make_evaluation()
    assert evaluation.evaluation_id == "eval-1"
    assert not hasattr(evaluation, "frame_id")


def test_krr_can_exceed_one_when_old_class_map_improves():
    krr = calculate_krr(old_map_before=0.8, old_map_after=0.88)

    evaluation = make_evaluation(
        old_map_before=0.8,
        old_map_after=0.88,
        krr=krr,
    )

    assert krr == pytest.approx(1.1)
    assert evaluation.krr == pytest.approx(1.1)


def test_incremental_evaluation_accepts_krr_calculated_from_float32_metrics():
    old_map_before = np.float32(0.8)
    old_map_after = np.float32(0.88)
    krr = old_map_after / old_map_before

    evaluation = make_evaluation(
        old_map_before=old_map_before,
        old_map_after=old_map_after,
        krr=krr,
    )

    assert evaluation.krr == krr


@pytest.mark.parametrize(
    ("old_map_before", "old_map_after", "message"),
    [
        pytest.param(0.0, 0.0, "old_map_before must be > 0", id="zero-denominator"),
        pytest.param(float("nan"), 0.5, "old_map_before must be finite", id="nan"),
        pytest.param(0.5, float("inf"), "old_map_after must be finite", id="infinity"),
        pytest.param(
            np.nextafter(0.0, 1.0),
            1.0,
            "krr must be finite",
            id="ratio-overflow",
        ),
    ],
)
def test_calculate_krr_rejects_undefined_or_non_finite_inputs(
    old_map_before,
    old_map_after,
    message,
):
    with pytest.raises(ContractError, match=message):
        calculate_krr(old_map_before, old_map_after)


def test_incremental_evaluation_rejects_krr_inconsistent_with_map_values():
    with pytest.raises(ContractError, match="krr must equal"):
        make_evaluation(krr=0.9)


def test_deployment_results_separate_timing_and_benchmark():
    assert make_timing().total_time_ms == 15.0
    benchmark = DeploymentBenchmarkResult(
        benchmark_id="bench-1",
        backend="cpu",
        model_versions=("det-ir-v1",),
        warmup_runs=10,
        measured_runs=100,
        avg_latency_ms=15.0,
        p95_latency_ms=18.0,
        end_to_end_fps=60.0,
    )
    assert benchmark.measured_runs == 100

    with pytest.raises(ContractError, match="total_time_ms"):
        DeploymentTimingResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            backend="cpu",
            model_versions=("det-ir-v1",),
            stage_times_ms={"detection": 20.0},
            total_time_ms=10.0,
        )


def test_deployment_timing_rejects_unrepresentable_stage_time_as_contract_error():
    with pytest.raises(
        ContractError,
        match=r"^stage_times_ms\[inference\] must be finite$",
    ):
        DeploymentTimingResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            backend="cpu",
            model_versions=("det-ir-v1",),
            stage_times_ms={"inference": 10**1000},
            total_time_ms=0.0,
        )


def test_pipeline_result_records_requested_resolved_and_fallback_route():
    result = PipelineResult(
        trace_id="trace-1",
        frame_id="ir_air_000001",
        scene=make_scene(),
        quality=make_quality(),
        strategy=make_strategy(),
        requested_detector_id="det_ir",
        resolved_detector_id="baseline",
        fallback_used=True,
        fallback_reason="requested_detector_unavailable",
        detections=make_detection(),
        incremental_selection=make_selection(),
        timing=make_timing(),
    )
    assert result.resolved_detector_id == "baseline"

    with pytest.raises(ContractError, match="requested_detector_id"):
        PipelineResult(
            trace_id="trace-1",
            frame_id="ir_air_000001",
            scene=make_scene(),
            quality=make_quality(),
            strategy=make_strategy(),
            requested_detector_id="det_sar",
            resolved_detector_id="det_sar",
            fallback_used=False,
            fallback_reason=None,
            detections=make_detection(),
            incremental_selection=make_selection(),
            timing=make_timing(),
        )

    with pytest.raises(ContractError, match="fallback_reason"):
        PipelineResult(
            trace_id="trace-1",
            frame_id="ir_air_000001",
            scene=make_scene(),
            quality=make_quality(),
            strategy=make_strategy(),
            requested_detector_id="det_ir",
            resolved_detector_id="baseline",
            fallback_used=True,
            fallback_reason=None,
            detections=make_detection(),
            incremental_selection=make_selection(),
            timing=make_timing(),
        )
