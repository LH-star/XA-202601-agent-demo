"""Scene-understanding exports without loading offline dependencies at import time."""

from __future__ import annotations

from importlib import import_module
from typing import Any


__all__ = ["BaselineSceneAnalyzer"]


def __getattr__(name: str) -> Any:
    if name != "BaselineSceneAnalyzer":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = import_module("scene_understanding.baseline").BaselineSceneAnalyzer
    globals()[name] = value
    return value
