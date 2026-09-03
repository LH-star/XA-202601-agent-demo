import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

from common.contracts_v1 import (
    DeploymentBenchmarkResult,
    DeploymentTimingResult,
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    IncrementalEvaluationResult,
    IncrementalSelectionResult,
    PipelineResult,
    QualityLevel,
    QualityResult,
    SceneDescriptionResult,
    SceneLabel,
    SceneResult,
    SensorResolutionResult,
    SensorType,
    Split,
    StrategyResult,
)
from common.serialization import to_dict


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "schemas"
SCHEMA_NAMES = {
    "frame_meta.schema.json",
    "scene_description_result.schema.json",
    "scene_result.schema.json",
    "sensor_resolution_result.schema.json",
    "quality_result.schema.json",
    "strategy_result.schema.json",
    "detection_request.schema.json",
    "detection_result.schema.json",
    "incremental_selection_result.schema.json",
    "incremental_evaluation_result.schema.json",
    "deployment_timing_result.schema.json",
    "deployment_benchmark_result.schema.json",
    "pipeline_result.schema.json",
}


def load_schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


def schema_registry() -> Registry:
    resources = []
    for name in SCHEMA_NAMES:
        schema = load_schema(name)
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def validate(name: str, payload: dict) -> None:
    Draft202012Validator(load_schema(name), registry=schema_registry()).validate(payload)


def test_contract_schema_inventory_is_complete_and_strict():
    assert {path.name for path in SCHEMA_DIR.glob("*.schema.json")} == SCHEMA_NAMES

    for name in SCHEMA_NAMES:
        schema = load_schema(name)
        Draft202012Validator.check_schema(schema)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["$id"].startswith("https://xa-202601.local/schemas/")
        assert schema["additionalProperties"] is False
        assert schema["required"]


def test_detection_schema_fixes_box_shape_and_warning_rules():
    schema = load_schema("detection_result.schema.json")
    box = schema["properties"]["boxes"]["items"]
    warnings = schema["properties"]["warnings"]

    assert box["minItems"] == 4
    assert box["maxItems"] == 4
    assert warnings["uniqueItems"] is True
    assert warnings["items"]["pattern"] == "^[a-z][a-z0-9_]*$"


def test_sensor_resolution_schema_requires_a_concrete_sensor_and_confidence() -> None:
    result = SensorResolutionResult("frame-1", "trace-1", SensorType.IR, 0.9, "sensor-v1")

    validate("sensor_resolution_result.schema.json", to_dict(result))


def test_pipeline_schema_keeps_sensor_resolution_optional_for_v1_readers() -> None:
    meta = FrameMeta("frame-1", Path("sample.png"), None, SensorType.IR, SceneLabel.AIR, Split.TEST, 8, 6, None, "raw")
    scene = SceneResult("frame-1", "trace-1", SceneLabel.AIR, SensorType.IR, 0.9, "scene-v1")
    quality = QualityResult("frame-1", "trace-1", 0.1, 0.8, 0.2, 0.7, QualityLevel.HIGH, "quality-v1")
    strategy = StrategyResult("frame-1", "trace-1", "det_ir", ("raw",), (8, 6), 0.25, 0.45, "none", False, "decision-v1")
    detections = DetectionResult("frame-1", "trace-1", (), (), (), "xyxy_pixels", "det-ir-v1", 1.0)
    selection = IncrementalSelectionResult("frame-1", "trace-1", False, "not_selected", 0.1, "selector-v1")
    timing = DeploymentTimingResult("frame-1", "trace-1", "cpu", ("scene-v1",), {"scene": 1.0}, 1.0)
    payload = to_dict(PipelineResult("trace-1", "frame-1", scene, quality, strategy, "det_ir", "det_ir", False, None, detections, selection, timing))
    del payload["sensor_resolution"]

    validate("pipeline_result.schema.json", payload)


def test_incremental_evaluation_schema_allows_improvement_and_rejects_zero_denominator():
    evaluation = IncrementalEvaluationResult(
        "eval-1",
        "round_1",
        "det-ir-v1",
        "det-ir-v2",
        "replay",
        0.8,
        0.88,
        1.1,
        0.6,
        100.0,
        True,
        None,
    )
    payload = to_dict(evaluation)

    validate("incremental_evaluation_result.schema.json", payload)

    payload["old_map_before"] = 0.0
    with pytest.raises(ValidationError):
        validate("incremental_evaluation_result.schema.json", payload)


def test_scene_description_schema_rejects_noncanonical_text():
    description = SceneDescriptionResult(
        "ir_air_000001",
        "trace-1",
        SceneLabel.AIR,
        SensorType.IR,
        0.9,
        QualityLevel.HIGH,
        0.1,
        0.8,
        0.2,
        0.7,
        "unknown",
        (
            "scene=air; sensor=IR; scene_confidence=0.900000; quality=high; "
            "blur=0.100000; contrast=0.800000; noise=0.200000; "
            "brightness=0.700000; weather=unknown"
        ),
        "scene-v1",
        "quality-v1",
    )
    payload = to_dict(description)
    payload["description"] = "scene=sea; sensor=IR; weather=sunny"

    with pytest.raises(ValidationError):
        validate("scene_description_result.schema.json", payload)


def test_scene_description_normalizes_negative_zero_for_schema_roundtrip():
    description_text = SceneDescriptionResult.canonical_description(
        scene_label=SceneLabel.AIR,
        sensor_type=SensorType.IR,
        scene_confidence=-0.0,
        quality_level=QualityLevel.HIGH,
        blur_score=-0.0,
        contrast_score=-0.0,
        noise_score=-0.0,
        brightness_score=-0.0,
    )
    description = SceneDescriptionResult(
        "ir_air_000001",
        "trace-1",
        SceneLabel.AIR,
        SensorType.IR,
        -0.0,
        QualityLevel.HIGH,
        -0.0,
        -0.0,
        -0.0,
        -0.0,
        "unknown",
        description_text,
        "scene-v1",
        "quality-v1",
    )
    payload = to_dict(description)

    assert "-0.000000" not in payload["description"]
    validate("scene_description_result.schema.json", payload)


def test_all_contract_samples_validate_against_their_schemas():
    meta = FrameMeta(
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
    )
    scene = SceneResult("ir_air_000001", "trace-1", SceneLabel.AIR, SensorType.IR, 0.9, "scene-v1")
    quality = QualityResult("ir_air_000001", "trace-1", 0.1, 0.8, 0.2, 0.7, QualityLevel.HIGH, "quality-v1")
    description = SceneDescriptionResult(
        "ir_air_000001",
        "trace-1",
        SceneLabel.AIR,
        SensorType.IR,
        0.9,
        QualityLevel.HIGH,
        0.1,
        0.8,
        0.2,
        0.7,
        "unknown",
        (
            "scene=air; sensor=IR; scene_confidence=0.900000; quality=high; "
            "blur=0.100000; contrast=0.800000; noise=0.200000; "
            "brightness=0.700000; weather=unknown"
        ),
        "scene-v1",
        "quality-v1",
    )
    strategy = StrategyResult("ir_air_000001", "trace-1", "det_ir", ("raw",), (640, 512), 0.25, 0.45, "none", False, "decision-v1")
    request = DetectionRequest("ir_air_000001", "trace-1", (640, 512), 0.25, 0.45)
    detections = DetectionResult("ir_air_000001", "trace-1", (), (), (), "xyxy_pixels", "det-ir-v1", 12.0)
    selection = IncrementalSelectionResult("ir_air_000001", "trace-1", False, "not_selected", 0.1, "selector-v1")
    evaluation = IncrementalEvaluationResult("eval-1", "round_1", "det-ir-v1", "det-ir-v2", "replay", 0.5, 0.49, 0.98, 0.6, 100.0, False, "not_promoted")
    timing = DeploymentTimingResult("ir_air_000001", "trace-1", "cpu", ("scene-v1", "det-ir-v1"), {"scene": 2.0, "detection": 12.0}, 15.0)
    benchmark = DeploymentBenchmarkResult("bench-1", "cpu", ("det-ir-v1",), 10, 100, 15.0, 18.0, 60.0)
    pipeline = PipelineResult("trace-1", "ir_air_000001", scene, quality, strategy, "det_ir", "det_ir", False, None, detections, selection, timing)

    samples = {
        "frame_meta.schema.json": meta,
        "scene_result.schema.json": scene,
        "quality_result.schema.json": quality,
        "scene_description_result.schema.json": description,
        "strategy_result.schema.json": strategy,
        "detection_request.schema.json": request,
        "detection_result.schema.json": detections,
        "incremental_selection_result.schema.json": selection,
        "incremental_evaluation_result.schema.json": evaluation,
        "deployment_timing_result.schema.json": timing,
        "deployment_benchmark_result.schema.json": benchmark,
        "pipeline_result.schema.json": pipeline,
    }
    for name, value in samples.items():
        validate(name, to_dict(value))


@pytest.mark.parametrize(
    "scene_confidence",
    [
        pytest.param(np.float32(0.5), id="float32"),
        pytest.param(np.longdouble(0.5), id="longdouble"),
    ],
)
def test_numpy_float_contract_value_serializes_as_a_schema_valid_json_number(scene_confidence):
    scene = SceneResult(
        "ir_air_000001",
        "trace-1",
        SceneLabel.AIR,
        SensorType.IR,
        scene_confidence,
        "scene-v1",
    )

    payload = to_dict(scene)
    serialized = json.dumps(payload, allow_nan=False)
    decoded = json.loads(serialized)

    assert isinstance(payload["scene_confidence"], float)
    assert not isinstance(payload["scene_confidence"], np.generic)
    assert decoded["scene_confidence"] == pytest.approx(0.5)
    validate("scene_result.schema.json", payload)


def test_schema_validation_rejects_missing_trace_bad_box_duplicate_warning_and_unknown_field():
    detection = {
        "contract_version": "1.0",
        "frame_id": "frame-1",
        "trace_id": "trace-1",
        "boxes": [[1.0, 2.0, 3.0]],
        "scores": [0.9],
        "labels": [0],
        "coordinate_format": "xyxy_pixels",
        "model_version": "det-v1",
        "inference_time_ms": 1.0,
        "warnings": ["empty_detection", "empty_detection"],
    }
    with pytest.raises(ValidationError):
        validate("detection_result.schema.json", detection)

    scene = {
        "contract_version": "1.0",
        "frame_id": "frame-1",
        "scene_label": "air",
        "sensor_type": "IR",
        "scene_confidence": 0.9,
        "model_version": "scene-v1",
        "warnings": [],
        "extra": True,
    }
    with pytest.raises(ValidationError):
        validate("scene_result.schema.json", scene)
