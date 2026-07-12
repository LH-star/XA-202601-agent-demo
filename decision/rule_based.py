"""Reference task decision engine using Contracts v1."""

from __future__ import annotations

from common.contracts import QualityResult, SceneLabel, SceneResult, SensorType, StrategyResult


class RuleBasedPlanner:
    """Choose a reference detector ID without claiming learned policy behavior."""

    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        detector_id = {
            SensorType.IR: "det_ir",
            SensorType.SAR: "det_sar",
        }.get(scene.sensor_type, "baseline")
        decision_fallback = scene.sensor_type is SensorType.UNKNOWN or scene.scene_label is SceneLabel.UNKNOWN
        confidence = 0.20 if scene.scene_label in {SceneLabel.FOREST, SceneLabel.URBAN} else 0.25
        warnings = ("unknown_scene",) if decision_fallback else ()
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id=detector_id,
            preprocess_ops=("raw",),
            input_size=(640, 512),
            conf_threshold=confidence,
            nms_threshold=0.45,
            fusion_mode="none",
            fallback_used=decision_fallback,
            strategy_version="rule_decision_v1",
            warnings=warnings,
        )
