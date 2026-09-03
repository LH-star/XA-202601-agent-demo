"""Pixel-only sensor resolver used before routing anonymous online frames."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from common.contracts import ImageInput, SensorResolutionResult, SensorType
from common.errors import RecoverableModelError


class LogitSensorResolver:
    """Map two finite logits ordered as ``(IR, SAR)`` to a typed result."""

    def __init__(
        self,
        predict_logits: Callable[[np.ndarray], np.ndarray],
        *,
        model_version: str,
        minimum_confidence: float = 0.75,
    ) -> None:
        if not callable(predict_logits):
            raise ValueError("predict_logits must be callable")
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        if not isinstance(minimum_confidence, (int, float)) or not 0.0 <= float(minimum_confidence) <= 1.0:
            raise ValueError("minimum_confidence must be between 0 and 1")
        self._predict_logits = predict_logits
        self.model_version = model_version.strip()
        self.minimum_confidence = float(minimum_confidence)

    def resolve(self, item: ImageInput, trace_id: str) -> SensorResolutionResult:
        try:
            logits = np.asarray(self._predict_logits(item.image), dtype=np.float32)
        except Exception as exc:
            raise RecoverableModelError(f"sensor_inference_failed: {exc}") from exc
        if logits.shape == (2,):
            logits = logits[None, :]
        if logits.shape != (1, 2) or not np.isfinite(logits).all():
            raise RecoverableModelError("sensor_logits_invalid")
        shifted = logits[0] - np.max(logits[0])
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        if not np.isfinite(probabilities).all():
            raise RecoverableModelError("sensor_probabilities_invalid")
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])
        sensor_type = (SensorType.IR, SensorType.SAR)[index]
        warnings = ("sensor_low_confidence",) if confidence < self.minimum_confidence else ()
        return SensorResolutionResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            sensor_type=sensor_type,
            sensor_confidence=confidence,
            model_version=self.model_version,
            warnings=warnings,
        )
