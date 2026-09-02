"""Torch-free scene input construction for ONNX and Ascend runtimes."""

from __future__ import annotations

import numpy as np
from PIL import Image

from common.errors import ConfigError


def scene_to_nchw_float32(image: object) -> np.ndarray:
    """Convert a public image value into the frozen scene-model NCHW tensor."""

    value = np.asarray(image)
    if value.size == 0 or value.ndim not in (2, 3):
        raise ConfigError("scene image must be a non-empty HxW or HxWxC array")
    if value.ndim == 3 and value.shape[2] == 1:
        value = value[:, :, 0]
    if value.ndim == 3 and value.shape[2] not in (1, 3, 4):
        raise ConfigError("scene image channel count must be 1, 3, or 4")
    if value.dtype != np.uint8:
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ConfigError("scene image must contain finite numeric values")
        value = np.clip(np.rint(value), 0, 255).astype(np.uint8)

    grayscale = Image.fromarray(value).convert("L")
    resized = grayscale.resize((224, 224), resample=Image.Resampling.BILINEAR)
    normalized = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(normalized[None, None, :, :])
