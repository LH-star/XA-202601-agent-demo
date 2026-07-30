"""Non-supervisory image-quality baseline for Contracts v1 integration."""

from __future__ import annotations

import numpy as np

from common.contracts import ImageInput, QualityLevel, QualityResult
from common.errors import ContractError


class BasicQualityEstimator:
    """Produce deterministic image statistics; not a weather or occlusion classifier."""

    def assess(self, item: ImageInput, trace_id: str) -> QualityResult:
        gray = item.image.astype(np.float32)
        if gray.ndim == 3:
            gray = gray.mean(axis=2)
        if gray.size == 0:
            return QualityResult(
                frame_id=item.meta.frame_id,
                trace_id=trace_id,
                blur_score=0.0,
                contrast_score=0.0,
                noise_score=0.0,
                brightness_score=0.0,
                quality_level=QualityLevel.LOW,
                model_version="quality_baseline_v1",
                warnings=("empty_image",),
            )
        if not np.isfinite(gray).all():
            raise ContractError("image values must be finite")
        brightness = float(np.clip(gray.mean() / 255.0, 0.0, 1.0))
        contrast = float(np.clip(gray.std() / 127.5, 0.0, 1.0))
        if gray.shape[0] < 2:
            noise = 0.0
        else:
            noise = float(np.clip(np.abs(np.diff(gray, axis=0)).mean() / 255.0, 0.0, 1.0))
        blur = float(np.clip(1.0 - noise, 0.0, 1.0))
        level = QualityLevel.HIGH if contrast >= 0.2 and noise <= 0.4 else QualityLevel.MEDIUM
        return QualityResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            blur_score=blur,
            contrast_score=contrast,
            noise_score=noise,
            brightness_score=brightness,
            quality_level=level,
            model_version="quality_baseline_v1",
            warnings=("quality_baseline",),
        )
