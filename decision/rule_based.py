"""Independent task-decision model producing detector strategy."""

from common.contracts import SceneResult, StrategyResult


class RuleBasedPlanner:
    def __init__(self, detector_name: str = "baseline") -> None:
        self.detector_name = detector_name

    def plan(self, scene: SceneResult) -> StrategyResult:
        fallback = scene.confidence < 0.5
        mode = "contrast" if scene.sensor_type == "ir" else "normalize"
        if fallback:
            mode = "safe_resize"
        confidence = 0.20 if scene.scene_type in {"forest", "urban"} else 0.25
        return StrategyResult(
            preprocessing_mode=mode,
            detector_name=self.detector_name,
            input_size=(640, 512),
            confidence_threshold=confidence,
            nms_threshold=0.45,
            sensor_weight=0.5 if scene.sensor_type == "unknown" else 1.0,
            fallback_used=fallback,
        )
