import numpy as np
import pytest

from common.contracts import DetectionResult, SceneResult
from common.errors import ContractError


def test_detection_result_rejects_mismatched_lengths():
    with pytest.raises(ContractError, match="same length"):
        DetectionResult(
            boxes=np.zeros((2, 4)),
            scores=np.ones(1),
            labels=np.zeros(2),
            inference_time=0.1,
            model_version="baseline-0.1.0",
        )


def test_scene_result_rejects_out_of_range_quality():
    with pytest.raises(ContractError, match=r"\[0, 1\]"):
        SceneResult("air", "ir", 1.2, 0, 0, 0, 0.8)

