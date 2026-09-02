"""Small deployable policy model for choosing a detector request."""

from __future__ import annotations

import torch
from torch import nn

from common.contracts import QualityResult, SceneResult, SensorType
from decision.features import (
    DECISION_CLASSES,
    DECISION_FEATURE_DIM,
    DecisionModelError,
    build_decision_feature_values,
)


def policy_target_for_sensor(sensor_type: SensorType) -> int:
    """Return the only eligible detector-expert target for a known sensor."""
    if sensor_type is SensorType.IR:
        return 0
    if sensor_type is SensorType.SAR:
        return 1
    raise DecisionModelError("unknown sensor does not have a formal policy target")


def build_decision_features(scene: SceneResult, quality: QualityResult) -> torch.Tensor:
    """Encode only public SceneResult and QualityResult values into a float tensor."""
    return torch.tensor(build_decision_feature_values(scene, quality), dtype=torch.float32)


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
