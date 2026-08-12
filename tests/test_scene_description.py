import pytest

from common.contracts import QualityLevel, QualityResult, SceneLabel, SceneResult, SensorType
from common.errors import ContractError
from pipeline.scene_description import build_scene_description


def make_scene(**overrides) -> SceneResult:
    values = {
        "frame_id": "ir_air_000001",
        "trace_id": "trace-1",
        "scene_label": SceneLabel.AIR,
        "sensor_type": SensorType.IR,
        "scene_confidence": 0.9,
        "model_version": "scene-v1",
        "warnings": ("unknown_scene", "shared_warning"),
    }
    values.update(overrides)
    return SceneResult(**values)


def make_quality(**overrides) -> QualityResult:
    values = {
        "frame_id": "ir_air_000001",
        "trace_id": "trace-1",
        "blur_score": 0.1,
        "contrast_score": 0.8,
        "noise_score": 0.2,
        "brightness_score": 0.7,
        "quality_level": QualityLevel.HIGH,
        "model_version": "quality-v1",
        "warnings": ("shared_warning", "low_contrast"),
    }
    values.update(overrides)
    return QualityResult(**values)


def test_builder_creates_deterministic_auditable_description():
    result = build_scene_description(make_scene(), make_quality())

    assert result.frame_id == "ir_air_000001"
    assert result.trace_id == "trace-1"
    assert result.weather == "unknown"
    assert result.scene_model_version == "scene-v1"
    assert result.quality_model_version == "quality-v1"
    assert result.warnings == ("unknown_scene", "shared_warning", "low_contrast")
    assert result.description == (
        "scene=air; sensor=IR; scene_confidence=0.900000; quality=high; "
        "blur=0.100000; contrast=0.800000; noise=0.200000; "
        "brightness=0.700000; weather=unknown"
    )
    assert result.frame_id not in result.description
    assert build_scene_description(make_scene(), make_quality()) == result


@pytest.mark.parametrize(
    ("scene_overrides", "quality_overrides", "message"),
    [
        pytest.param({}, {"frame_id": "other"}, "frame_id", id="frame-id"),
        pytest.param({}, {"trace_id": "other"}, "trace_id", id="trace-id"),
    ],
)
def test_builder_rejects_mismatched_source_identity(
    scene_overrides,
    quality_overrides,
    message,
):
    with pytest.raises(ContractError, match=message):
        build_scene_description(
            make_scene(**scene_overrides),
            make_quality(**quality_overrides),
        )
