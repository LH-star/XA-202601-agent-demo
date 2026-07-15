"""Candidate SAR image-processing presets."""

from __future__ import annotations


SAR_PROCESS_PRESETS = {
    "raw": {"mode": "raw"},
    "clahe": {"mode": "clahe", "clip_limit": 1.5, "tile_grid_size": 8},
    "denoise": {"mode": "denoise", "median_filter_size": 3},
    "denoise_light": {"mode": "denoise_light", "median_filter_size": 3},
    "denoise_medium": {"mode": "denoise_medium", "median_filter_size": 5},
    "denoise_strong": {"mode": "denoise_strong", "median_filter_size": 7},
    "sharpen": {"mode": "sharpen", "radius": 1.0, "percent": 125, "threshold": 4},
    "brightness": {"mode": "brightness", "factor": 1.05},
    "clahe_denoise": {
        "mode": "clahe_denoise",
        "clip_limit": 1.5,
        "tile_grid_size": 8,
        "median_filter_size": 3,
    },
}


def get_sar_preset(mode: str) -> dict[str, object]:
    if mode not in SAR_PROCESS_PRESETS:
        raise ValueError(f"unknown SAR process mode: {mode}")
    return dict(SAR_PROCESS_PRESETS[mode])
