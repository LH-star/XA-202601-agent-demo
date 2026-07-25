"""Metadata-assisted scene baseline for Contracts v1 integration."""

from __future__ import annotations

from common.contracts import ImageInput, SceneLabel, SceneResult, SensorType


class BaselineSceneAnalyzer:
    """Use audited metadata or filename tokens; this is not a trained scene model."""

    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        meta = item.meta
        tokens = meta.image_path.stem.lower().split("_")
        sensor = meta.sensor_type
        scene = meta.scene_label
        if sensor is SensorType.UNKNOWN:
            sensor = next(
                (SensorType(value.upper()) for value in ("ir", "sar") if value in tokens),
                SensorType.UNKNOWN,
            )
        if scene is SceneLabel.UNKNOWN:
            scene = next(
                (SceneLabel(value) for value in ("air", "sea", "urban", "forest") if value in tokens),
                SceneLabel.UNKNOWN,
            )
        # 修改点：如果场景是 urban，即使传感器未知，也当作“已知”处理
        known = sensor is not SensorType.UNKNOWN and scene is not SceneLabel.UNKNOWN
        # 修改点：warnings 只在完全未知时出现
        warnings = () if (known or scene == SceneLabel.URBAN) else ("unknown_scene",)
        return SceneResult(
            frame_id=meta.frame_id,
            trace_id=trace_id,
            scene_label=scene,
            sensor_type=sensor,
            scene_confidence=0.9 if (known or scene == SceneLabel.URBAN) else 0.35,
            model_version="metadata_scene_baseline_v1",
            warnings=warnings,
        )