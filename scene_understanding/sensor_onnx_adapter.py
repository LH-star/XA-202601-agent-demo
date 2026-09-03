"""ONNX Runtime implementation of the anonymous IR/SAR sensor resolver."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.contracts import ImageInput, SensorResolutionResult
from common.errors import BackendUnavailable, RecoverableModelError
from deployment.onnx_runtime_backend import ONNXRuntimeBackend
from scene_understanding.numpy_preprocessing import scene_to_nchw_float32
from scene_understanding.sensor_resolver import LogitSensorResolver


class OnnxSensorResolver:
    """Infer IR/SAR solely from pixels using a static two-logit ONNX model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str = "sensor_v1@1.0.0",
        minimum_confidence: float = 0.75,
    ) -> None:
        self.model_path = Path(model_path)
        try:
            self.runtime = ONNXRuntimeBackend(self.model_path)
        except Exception as exc:
            raise BackendUnavailable(f"unable to load sensor ONNX model: {exc}") from exc
        self._resolver = LogitSensorResolver(
            self._predict_logits,
            model_version=model_version,
            minimum_confidence=minimum_confidence,
        )

    def _predict_logits(self, image: np.ndarray) -> np.ndarray:
        try:
            outputs = self.runtime.run(scene_to_nchw_float32(image))
        except Exception as exc:
            raise RecoverableModelError(f"sensor_onnx_inference_failed: {exc}") from exc
        if len(outputs) != 1:
            raise RecoverableModelError(f"sensor_onnx_output_count_invalid: expected 1, got {len(outputs)}")
        return np.asarray(outputs[0], dtype=np.float32)

    def resolve(self, item: ImageInput, trace_id: str) -> SensorResolutionResult:
        return self._resolver.resolve(item, trace_id)
