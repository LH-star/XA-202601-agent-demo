"""Tests for detector input conversion shared by PyTorch and ONNX paths."""

from __future__ import annotations

import numpy as np
import pytest

from common.errors import ConfigError
from detection.preprocessing import image_to_bgr_uint8, letterbox_bgr_to_rgb_chw_float32


def test_grayscale_contract_image_is_replicated_to_three_bgr_channels() -> None:
    image = np.array([[0, 127], [255, 64]], dtype=np.uint8)

    converted = image_to_bgr_uint8(image)

    assert converted.shape == (2, 2, 3)
    assert np.array_equal(converted[:, :, 0], image)
    assert np.array_equal(converted[:, :, 1], image)
    assert np.array_equal(converted[:, :, 2], image)


def test_rgb_contract_image_is_converted_to_bgr_for_ultralytics() -> None:
    rgb = np.array([[[10, 20, 30]]], dtype=np.uint8)

    assert image_to_bgr_uint8(rgb).tolist() == [[[30, 20, 10]]]


def test_letterbox_reference_tensor_is_rgb_nchw_and_normalized() -> None:
    rgb = np.full((2, 4, 3), [10, 20, 30], dtype=np.uint8)

    tensor = letterbox_bgr_to_rgb_chw_float32(rgb, 4)

    assert tensor.shape == (1, 3, 4, 4)
    assert tensor.dtype == np.float32
    assert tensor[0, :, 1, 0] == pytest.approx(np.array([10, 20, 30]) / 255.0)
    assert tensor[0, :, 0, 0] == pytest.approx(np.array([114, 114, 114]) / 255.0)


@pytest.mark.parametrize("bad", [0, -1, True])
def test_letterbox_rejects_invalid_model_input_size(bad: object) -> None:
    with pytest.raises(ConfigError, match="model_input_size"):
        letterbox_bgr_to_rgb_chw_float32(np.zeros((2, 2), dtype=np.uint8), bad)  # type: ignore[arg-type]
