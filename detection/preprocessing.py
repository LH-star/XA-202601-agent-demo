"""Shared detector image preparation for the PyTorch and ONNX paths."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import cv2
except ModuleNotFoundError:  # pragma: no cover - exercised by minimal host environments
    cv2 = None

from common.errors import ConfigError


def image_to_bgr_uint8(image: Any) -> np.ndarray:
    """Convert a contract image into the BGR uint8 convention expected by Ultralytics.

    The public data layer supplies RGB images when color is available.  The
    reference pipeline deliberately loads single-channel IR/SAR frames, so
    grayscale frames are replicated into three identical channels here.
    """
    value = np.asarray(image)
    if value.ndim == 2:
        value = np.repeat(value[:, :, None], 3, axis=2)
    elif value.ndim == 3 and value.shape[2] == 1:
        value = np.repeat(value, 3, axis=2)
    elif value.ndim == 3 and value.shape[2] == 3:
        value = value[:, :, ::-1]
    else:
        raise ConfigError("detector image must be HxW, HxWx1, or HxWx3")

    if value.dtype == np.uint8:
        return np.ascontiguousarray(value)
    if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
        raise ConfigError("detector image must contain finite numeric values")
    if np.issubdtype(value.dtype, np.floating) and value.size and value.min() >= 0 and value.max() <= 1:
        value = value * 255.0
    return np.ascontiguousarray(np.clip(np.rint(value), 0, 255).astype(np.uint8))


def letterbox_bgr_to_rgb_chw_float32(image: Any, model_input_size: int) -> np.ndarray:
    """Build the static NCHW ONNX input used by the frozen YOLO v1 export."""
    if isinstance(model_input_size, bool) or not isinstance(model_input_size, int) or model_input_size <= 0:
        raise ConfigError("model_input_size must be a positive integer")
    bgr = image_to_bgr_uint8(image)
    height, width = bgr.shape[:2]
    ratio = min(model_input_size / height, model_input_size / width)
    resized_width = int(round(width * ratio))
    resized_height = int(round(height * ratio))
    if (resized_width, resized_height) != (width, height):
        if cv2 is not None:
            bgr = cv2.resize(bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        else:
            from PIL import Image

            bgr = np.asarray(
                Image.fromarray(bgr).resize((resized_width, resized_height), resample=Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )

    pad_width = model_input_size - resized_width
    pad_height = model_input_size - resized_height
    left = int(round(pad_width / 2 - 0.1))
    right = int(round(pad_width / 2 + 0.1))
    top = int(round(pad_height / 2 - 0.1))
    bottom = int(round(pad_height / 2 + 0.1))
    if cv2 is not None:
        bgr = cv2.copyMakeBorder(
            bgr,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
    else:
        bgr = np.pad(bgr, ((top, bottom), (left, right), (0, 0)), mode="constant", constant_values=114)
    rgb = bgr[:, :, ::-1]
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, :, :, :])
