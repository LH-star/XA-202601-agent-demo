"""Shared sensor-aware image-processing API."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from common.errors import ConfigError
from data_pipeline.augmentation_ir import IR_PROCESS_PRESETS
from data_pipeline.augmentation_sar import SAR_PROCESS_PRESETS


PROCESS_MODES = {
    "raw",
    "clahe",
    "denoise",
    "denoise_light",
    "denoise_medium",
    "denoise_strong",
    "sharpen",
    "brightness",
    "clahe_denoise",
}


def sensor_from_filename(path: str | Path) -> str:
    token = Path(path).stem.lower().split("_", 1)[0]
    return token.upper() if token in {"ir", "sar"} else "UNKNOWN"


def get_process_parameters(
    mode: str,
    sensor: str,
    brightness_factor: float | None = None,
) -> dict[str, object]:
    if sensor == "IR":
        presets = IR_PROCESS_PRESETS
    elif sensor == "SAR":
        presets = SAR_PROCESS_PRESETS
    else:
        raise ConfigError(f"unsupported sensor for image processing: {sensor}")

    try:
        parameters = dict(presets[mode])
    except KeyError as exc:
        raise ConfigError(f"unknown process mode: {mode}") from exc

    if mode == "brightness" and brightness_factor is not None:
        if isinstance(brightness_factor, (bool, np.bool_)):
            valid_override = False
        else:
            try:
                valid_override = math.isfinite(brightness_factor) and brightness_factor > 0
            except TypeError:
                valid_override = False
        if not valid_override:
            raise ConfigError("brightness_factor must be a positive finite number")
        parameters["factor"] = brightness_factor
    return parameters


def processing_backend(mode: str) -> str:
    if mode not in PROCESS_MODES:
        raise ConfigError(f"unknown process mode: {mode}")
    if mode == "raw":
        return "copy"
    if mode in {"clahe", "clahe_denoise"}:
        return "opencv"
    return "pillow"


def _apply_preserving_rgba_alpha(
    image: Image.Image,
    transform: Callable[[Image.Image], Image.Image],
) -> Image.Image:
    if image.mode != "RGBA":
        return transform(image)
    alpha = image.getchannel("A").copy()
    processed = transform(image.convert("RGB"))
    processed.putalpha(alpha)
    return processed


def _apply_clahe(image: Image.Image, parameters: dict[str, object]) -> Image.Image:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ConfigError("OpenCV is required for CLAHE processing") from exc

    tile_grid_size = int(parameters["tile_grid_size"])
    clahe = cv2.createCLAHE(
        clipLimit=float(parameters["clip_limit"]),
        tileGridSize=(tile_grid_size, tile_grid_size),
    )
    if image.mode not in {"RGB", "RGBA"}:
        if image.mode != "L":
            raise ConfigError(f"unsupported image mode for CLAHE processing: {image.mode}")

    def transform(working_image: Image.Image) -> Image.Image:
        if working_image.mode == "L":
            return Image.fromarray(clahe.apply(np.asarray(working_image)))
        lab = cv2.cvtColor(np.asarray(working_image), cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        merged = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
        return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))

    return _apply_preserving_rgba_alpha(image, transform)


def process_image(
    image: Image.Image,
    mode: str,
    *,
    sensor: str,
    brightness_factor: float | None = None,
) -> Image.Image:
    if mode not in PROCESS_MODES:
        raise ConfigError(f"unknown process mode: {mode}")
    if mode == "raw":
        return image.copy()

    parameters = get_process_parameters(mode, sensor, brightness_factor)
    if mode == "clahe":
        return _apply_clahe(image, parameters)
    if mode in {"denoise", "denoise_light", "denoise_medium", "denoise_strong"}:
        size = int(parameters["median_filter_size"])
        return _apply_preserving_rgba_alpha(
            image,
            lambda working_image: working_image.filter(ImageFilter.MedianFilter(size=size)),
        )
    if mode == "sharpen":
        unsharp_mask = ImageFilter.UnsharpMask(
            radius=float(parameters["radius"]),
            percent=int(parameters["percent"]),
            threshold=int(parameters["threshold"]),
        )
        return _apply_preserving_rgba_alpha(
            image,
            lambda working_image: working_image.filter(unsharp_mask),
        )
    if mode == "brightness":
        return _apply_preserving_rgba_alpha(
            image,
            lambda working_image: ImageEnhance.Brightness(working_image).enhance(float(parameters["factor"])),
        )
    if mode == "clahe_denoise":
        size = int(parameters["median_filter_size"])
        return _apply_preserving_rgba_alpha(
            image,
            lambda working_image: _apply_clahe(working_image, parameters).filter(
                ImageFilter.MedianFilter(size=size)
            ),
        )
    raise AssertionError(f"unhandled process mode: {mode}")
