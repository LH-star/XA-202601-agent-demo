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
        scene_known = scene is not SceneLabel.UNKNOWN
        sensor_known = sensor is not SensorType.UNKNOWN

        warnings: list[str] = []
        if not scene_known:
            warnings.append("unknown_scene")
        if not sensor_known:
            warnings.append("unknown_sensor")

        scene_confidence = 0.9 if scene_known else 0.35

        return SceneResult(
            frame_id=meta.frame_id,
            trace_id=trace_id,
            scene_label=scene,
            sensor_type=sensor,
            scene_confidence=scene_confidence,
            model_version="metadata_scene_baseline_v1",
            warnings=tuple(warnings),
        )