"""Candidate IR image-processing presets."""

from __future__ import annotations


IR_PROCESS_PRESETS = {
    "raw": {"mode": "raw"},
    "clahe": {"mode": "clahe", "clip_limit": 2.0, "tile_grid_size": 8},
    "denoise": {"mode": "denoise", "median_filter_size": 3},
    "denoise_light": {"mode": "denoise_light", "median_filter_size": 3},
    "denoise_medium": {"mode": "denoise_medium", "median_filter_size": 5},
    "denoise_strong": {"mode": "denoise_strong", "median_filter_size": 7},
    "sharpen": {"mode": "sharpen", "radius": 1.2, "percent": 150, "threshold": 3},
    "brightness": {"mode": "brightness", "factor": 1.12},
    "clahe_denoise": {
        "mode": "clahe_denoise",
        "clip_limit": 2.0,
        "tile_grid_size": 8,
        "median_filter_size": 3,
    },
}


def get_ir_preset(mode: str) -> dict[str, object]:
    if mode not in IR_PROCESS_PRESETS:
        raise ValueError(f"unknown IR process mode: {mode}")
    return dict(IR_PROCESS_PRESETS[mode])
