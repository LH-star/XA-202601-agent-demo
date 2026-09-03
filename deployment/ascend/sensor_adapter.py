"""Ascend OM implementation of the anonymous IR/SAR sensor resolver."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.contracts import ImageInput, SensorResolutionResult
from common.errors import BackendUnavailable, RecoverableModelError
from deployment.ascend.runtime import AscendModelSession, AscendRuntime
from scene_understanding.numpy_preprocessing import scene_to_nchw_float32
from scene_understanding.sensor_resolver import LogitSensorResolver


class AscendSensorResolver:
    """Run static sensor_v1 logits through ACL without inspecting image metadata."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str = "sensor_v1@1.0.0",
        minimum_confidence: float = 0.75,
        device_id: int = 0,
        runtime: AscendRuntime | None = None,
        session_factory: Callable[..., Any] = AscendModelSession,
    ) -> None:
        self.model_path = Path(model_path)
        self._session: Any | None = None
        self._closed = False
        if not self.model_path.is_file():
            raise BackendUnavailable(f"Ascend sensor OM model does not exist: {self.model_path}")
        try:
            kwargs: dict[str, Any] = {"device_id": device_id}
            if runtime is not None:
                kwargs["runtime"] = runtime
            self._session = session_factory(self.model_path, **kwargs)
        except Exception as exc:
            self.close()
            raise BackendUnavailable(f"unable to initialize Ascend sensor model: {exc}") from exc
        self._resolver = LogitSensorResolver(
            self._predict_logits,
            model_version=model_version,
            minimum_confidence=minimum_confidence,
        )

    def _predict_logits(self, image: np.ndarray) -> np.ndarray:
        if self._closed or self._session is None:
            raise BackendUnavailable("Ascend sensor model is closed")
        try:
            outputs = self._session.run(scene_to_nchw_float32(image))
        except RecoverableModelError:
            raise
        except Exception as exc:
            raise RecoverableModelError(f"sensor_ascend_inference_failed: {exc}") from exc
        if len(outputs) != 1:
            raise RecoverableModelError(f"sensor_ascend_output_count_invalid: expected 1, got {len(outputs)}")
        return np.asarray(outputs[0], dtype=np.float32)

    def resolve(self, item: ImageInput, trace_id: str) -> SensorResolutionResult:
        return self._resolver.resolve(item, trace_id)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        session, self._session = self._session, None
        if session is not None and hasattr(session, "close"):
            session.close()
