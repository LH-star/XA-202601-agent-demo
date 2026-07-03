"""Metadata-assisted scene baseline for pipeline demonstration."""

import numpy as np

from common.contracts import ImageInput, SceneResult


class BaselineSceneAnalyzer:
    def analyze(self, item: ImageInput) -> SceneResult:
        tokens = item.source_path.stem.lower().split("_")
        sensor = next((v for v in ("ir", "sar") if v in tokens), "unknown")
        scene = next((v for v in ("air", "sea", "urban", "forest") if v in tokens), "unknown")
        gray = item.image.astype(np.float32)
        if gray.ndim == 3:
            gray = gray.mean(axis=2)
        normalized_std = float(np.clip(gray.std() / 127.5, 0.0, 1.0))
        noise = float(np.clip(np.abs(np.diff(gray, axis=0)).mean() / 255.0, 0.0, 1.0))
        quality = float(np.clip(1.0 - noise, 0.0, 1.0))
        confidence = 0.9 if sensor != "unknown" and scene != "unknown" else 0.35
        return SceneResult(
            scene_type=scene,
            sensor_type=sensor,
            infrared_quality=quality if sensor == "ir" else 0.0,
            sar_quality=quality if sensor == "sar" else 0.0,
            noise_level=noise,
            interference_level=normalized_std * 0.25,
            confidence=confidence,
            warnings=("MVP metadata-assisted baseline; not a trained accuracy result",),
        )

