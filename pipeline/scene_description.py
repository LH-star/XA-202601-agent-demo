"""Auditable description derived only from structured scene and quality results."""

from common.contracts import QualityResult, SceneDescriptionResult, SceneResult
from common.errors import ContractError


def build_scene_description(
    scene: SceneResult,
    quality: QualityResult,
) -> SceneDescriptionResult:
    """Build deterministic text without consulting filenames or label metadata."""

    if not isinstance(scene, SceneResult):
        raise ContractError("scene must be a SceneResult")
    if not isinstance(quality, QualityResult):
        raise ContractError("quality must be a QualityResult")
    if scene.frame_id != quality.frame_id:
        raise ContractError("scene and quality frame_id must match")
    if scene.trace_id != quality.trace_id:
        raise ContractError("scene and quality trace_id must match")

    description = (
        f"scene={scene.scene_label.value}; sensor={scene.sensor_type.value}; "
        f"scene_confidence={float(scene.scene_confidence):.6f}; "
        f"quality={quality.quality_level.value}; "
        f"blur={float(quality.blur_score):.6f}; "
        f"contrast={float(quality.contrast_score):.6f}; "
        f"noise={float(quality.noise_score):.6f}; "
        f"brightness={float(quality.brightness_score):.6f}; weather=unknown"
    )
    warnings = tuple(dict.fromkeys((*scene.warnings, *quality.warnings)))

    return SceneDescriptionResult(
        frame_id=scene.frame_id,
        trace_id=scene.trace_id,
        scene_label=scene.scene_label,
        sensor_type=scene.sensor_type,
        scene_confidence=scene.scene_confidence,
        quality_level=quality.quality_level,
        blur_score=quality.blur_score,
        contrast_score=quality.contrast_score,
        noise_score=quality.noise_score,
        brightness_score=quality.brightness_score,
        weather="unknown",
        description=description,
        scene_model_version=scene.model_version,
        quality_model_version=quality.model_version,
        warnings=warnings,
    )
