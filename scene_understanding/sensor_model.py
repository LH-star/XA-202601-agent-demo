"""Binary sensor classifier architecture used for anonymous IR/SAR routing."""

from __future__ import annotations

from torch import nn

from scene_understanding.model import build_scene_model


SENSOR_CLASSES = ("IR", "SAR")


def build_sensor_model() -> nn.Module:
    """Build the grayscale two-logit classifier without loading external weights."""
    return build_scene_model(num_classes=len(SENSOR_CLASSES), input_channels=1)
