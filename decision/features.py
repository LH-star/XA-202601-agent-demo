"""Runtime-neutral feature construction for the formal decision policy."""

from __future__ import annotations

import numpy as np

from common.contracts import QualityResult, SceneLabel, SceneResult, SensorType


SCENE_LABELS = (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)
SENSOR_TYPES = (SensorType.IR, SensorType.SAR, SensorType.UNKNOWN)
DECISION_CLASSES = ("det_ir", "det_sar")
DECISION_FEATURE_DIM = len(SCENE_LABELS) + len(SENSOR_TYPES) + 4


class DecisionModelError(ValueError):
    """Raised when the policy receives incompatible Contracts v1 values."""


def build_decision_feature_values(scene: SceneResult, quality: QualityResult) -> tuple[float, ...]:
    """Encode the public scene and quality values once for every runtime."""

    if scene.frame_id != quality.frame_id:
        raise DecisionModelError("scene and quality frame_id must match")
    if scene.trace_id != quality.trace_id:
        raise DecisionModelError("scene and quality trace_id must match")
    values = [0.0] * DECISION_FEATURE_DIM
    if scene.scene_label in SCENE_LABELS:
        values[SCENE_LABELS.index(scene.scene_label)] = 1.0
    sensor_offset = len(SCENE_LABELS)
    values[sensor_offset + SENSOR_TYPES.index(scene.sensor_type)] = 1.0
    values[-4:] = (
        quality.blur_score,
        quality.contrast_score,
        quality.noise_score,
        quality.brightness_score,
    )
    return tuple(values)


def build_decision_features_numpy(scene: SceneResult, quality: QualityResult) -> np.ndarray:
    """Return the static batch-one float32 ONNX/OM input tensor."""

    return np.asarray([build_decision_feature_values(scene, quality)], dtype=np.float32)
