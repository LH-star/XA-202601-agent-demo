"""Small deployable policy model for choosing a detector request."""

from __future__ import annotations

import torch
from torch import nn

from common.contracts import QualityResult, SceneLabel, SceneResult, SensorType


SCENE_LABELS = (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)
SENSOR_TYPES = (SensorType.IR, SensorType.SAR, SensorType.UNKNOWN)
DECISION_CLASSES = ("det_ir", "det_sar")
DECISION_FEATURE_DIM = len(SCENE_LABELS) + len(SENSOR_TYPES) + 4


class DecisionModelError(ValueError):
    """Raised when the policy model is given incompatible Contracts v1 values."""


def policy_target_for_sensor(sensor_type: SensorType) -> int:
    """Return the only eligible detector-expert target for a known sensor."""
    if sensor_type is SensorType.IR:
        return 0
    if sensor_type is SensorType.SAR:
        return 1
    raise DecisionModelError("unknown sensor does not have a formal policy target")


def build_decision_features(scene: SceneResult, quality: QualityResult) -> torch.Tensor:
    """Encode only public SceneResult and QualityResult values into a float tensor."""
    if scene.frame_id != quality.frame_id:
        raise DecisionModelError("scene and quality frame_id must match")
    if scene.trace_id != quality.trace_id:
        raise DecisionModelError("scene and quality trace_id must match")
    values = [0.0] * DECISION_FEATURE_DIM
    if scene.scene_label in SCENE_LABELS:
        values[SCENE_LABELS.index(scene.scene_label)] = 1.0
    sensor_offset = len(SCENE_LABELS)
    values[sensor_offset + SENSOR_TYPES.index(scene.sensor_type)] = 1.0
    values[-4:] = [
        quality.blur_score,
        quality.contrast_score,
        quality.noise_score,
        quality.brightness_score,
    ]
    return torch.tensor(values, dtype=torch.float32)


class DecisionPolicyNetwork(nn.Module):
    """A compact MLP whose output classes are the requested detector IDs."""

    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(DECISION_FEATURE_DIM, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(DECISION_CLASSES)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)
