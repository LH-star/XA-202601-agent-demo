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
        # === 修改开始 ===
        # 场景是否已知（与传感器无关）
        scene_known = scene is not SceneLabel.UNKNOWN
        
        # 传感器是否已知（单独记录，不影响场景置信度）
        sensor_known = sensor is not SensorType.UNKNOWN
        
        # 警告：只有场景未知时才报 unknown_scene
        warnings = () if scene_known else ("unknown_scene",)
        
        # 置信度：只要场景已知就给 0.9，否则 0.35
        scene_confidence = 0.9 if scene_known else 0.35
        # === 修改结束 ===
        
        return SceneResult(
            frame_id=meta.frame_id,
            trace_id=trace_id,
            scene_label=scene,
            sensor_type=sensor,
            scene_confidence=scene_confidence,
            model_version="metadata_scene_baseline_v1",
            warnings=warnings,
        )