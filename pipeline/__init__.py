"""Pipeline public exports without eagerly importing optional assemblies."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "V1Pipeline": ("pipeline.v1_controller", "V1Pipeline"),
    "build_scene_description": ("pipeline.scene_description", "build_scene_description"),
    "build_v1_demo_pipeline": ("pipeline.controller", "build_v1_demo_pipeline"),
    "load_v1_image_input": ("pipeline.controller", "load_v1_image_input"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load a requested pipeline entry point without forcing all runtime backends."""

    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
