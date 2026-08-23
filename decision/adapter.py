"""Contracts v1 adapter around the learned detector-request policy."""

from __future__ import annotations

from pathlib import Path

import torch

from common.contracts import QualityResult, SceneResult, SensorType, StrategyResult
from decision.model import DECISION_CLASSES, DecisionPolicyNetwork, build_decision_features


class LearnedDecisionEngine:
    """Choose a requested detector without resolving or executing it."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        model_version: str = "decision_v1",
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.model_version = model_version.strip()
        self.model = DecisionPolicyNetwork().to(self.device)
        state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        if scene.sensor_type is SensorType.UNKNOWN:
            return StrategyResult(
                frame_id=scene.frame_id,
                trace_id=scene.trace_id,
                detector_id="baseline",
                preprocess_ops=("raw",),
                input_size=(640, 512),
                conf_threshold=0.25,
                nms_threshold=0.45,
                fusion_mode="none",
                fallback_used=True,
                strategy_version=self.model_version,
                warnings=("unknown_sensor",),
            )
        features = build_decision_features(scene, quality).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            predicted_index = int(self.model(features).argmax(dim=1).item())
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id=DECISION_CLASSES[predicted_index],
            preprocess_ops=("raw",),
            input_size=(640, 512),
            conf_threshold=0.25,
            nms_threshold=0.45,
            fusion_mode="none",
            fallback_used=False,
            strategy_version=self.model_version,
            warnings=(),
        )
