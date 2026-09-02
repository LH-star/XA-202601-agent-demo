from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from common.contracts import QualityLevel, QualityResult, SceneLabel, SceneResult, SensorType


def _scene() -> SceneResult:
    return SceneResult(
        frame_id="frame_001",
        trace_id="trace_001",
        scene_label=SceneLabel.SEA,
        sensor_type=SensorType.IR,
        scene_confidence=0.9,
        model_version="scene_v1",
    )


def _quality() -> QualityResult:
    return QualityResult(
        frame_id="frame_001",
        trace_id="trace_001",
        blur_score=0.8,
        contrast_score=0.4,
        noise_score=0.2,
        brightness_score=0.5,
        quality_level=QualityLevel.HIGH,
        model_version="quality_baseline_v1",
    )


def test_scene_numpy_preprocessing_matches_frozen_torchvision_evaluation_transform() -> None:
    from scene_understanding.numpy_preprocessing import scene_to_nchw_float32
    from scene_understanding.preprocessing import build_scene_evaluation_transform

    image = np.arange(64 * 80, dtype=np.uint8).reshape(64, 80)
    expected = build_scene_evaluation_transform()(Image.fromarray(image)).unsqueeze(0).numpy()

    actual = scene_to_nchw_float32(image)

    assert actual.shape == (1, 1, 224, 224)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_decision_numpy_features_match_torch_features() -> None:
    from decision.features import build_decision_features_numpy
    from decision.model import build_decision_features

    expected = build_decision_features(_scene(), _quality()).unsqueeze(0).numpy()
    actual = build_decision_features_numpy(_scene(), _quality())

    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_decision_numpy_features_reject_identity_mismatch() -> None:
    from decision.features import DecisionModelError, build_decision_features_numpy

    mismatched_quality = QualityResult(
        frame_id="other",
        trace_id="trace_001",
        blur_score=0.8,
        contrast_score=0.4,
        noise_score=0.2,
        brightness_score=0.5,
        quality_level=QualityLevel.HIGH,
        model_version="quality_baseline_v1",
    )

    with pytest.raises(DecisionModelError, match="frame_id"):
        build_decision_features_numpy(_scene(), mismatched_quality)
