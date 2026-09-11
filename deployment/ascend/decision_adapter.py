"""Ascend OM implementation of the public task-decision Contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.contracts import QualityResult, SceneResult, SensorType, StrategyResult
from common.errors import BackendUnavailable, RecoverableModelError
from decision.features import DECISION_CLASSES, build_decision_features_numpy
from deployment.ascend.runtime import AscendModelSession, AscendRuntime


class AscendDecisionEngine:
    """Select the detector through the static Ascend decision-policy OM model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str = "decision_v1",
        input_size: tuple[int, int] = (640, 512),
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        device_id: int = 0,
        runtime: AscendRuntime | None = None,
        session_factory: Callable[..., Any] = AscendModelSession,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        self.model_path = Path(model_path)
        self.model_version = model_version.strip()
        if len(input_size) != 2 or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in input_size):
            raise ValueError("input_size must be a pair of positive integers")
        if not 0.0 <= confidence_threshold <= 1.0 or not 0.0 <= nms_threshold <= 1.0:
            raise ValueError("confidence_threshold and nms_threshold must be within [0, 1]")
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self._session: Any | None = None
        self._closed = False
        if not self.model_path.is_file():
            raise BackendUnavailable(f"Ascend OM model does not exist: {self.model_path}")
        try:
            kwargs: dict[str, Any] = {"device_id": device_id}
            if runtime is not None:
                kwargs["runtime"] = runtime
            self._session = session_factory(self.model_path, **kwargs)
        except Exception as exc:
            self.close()
            raise BackendUnavailable(f"unable to initialize Ascend decision model: {exc}") from exc

    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        if scene.sensor_type is SensorType.UNKNOWN:
            return StrategyResult(
                frame_id=scene.frame_id,
                trace_id=scene.trace_id,
                detector_id="baseline",
                preprocess_ops=("raw",),
                input_size=self.input_size,
                conf_threshold=self.confidence_threshold,
                nms_threshold=self.nms_threshold,
                fusion_mode="none",
                fallback_used=True,
                strategy_version=self.model_version,
                warnings=("unknown_sensor",),
            )
        if self._closed or self._session is None:
            raise BackendUnavailable("Ascend decision model is closed")
        try:
            outputs = self._session.run(build_decision_features_numpy(scene, quality))
        except RecoverableModelError:
            raise
        except Exception as exc:
            raise RecoverableModelError(f"decision_ascend_inference_failed: {exc}") from exc
        if len(outputs) != 1:
            raise RecoverableModelError(f"decision_ascend_output_count_invalid: expected 1, got {len(outputs)}")
        logits = np.asarray(outputs[0], dtype=np.float32)
        if logits.shape != (1, len(DECISION_CLASSES)) or not np.isfinite(logits).all():
            raise RecoverableModelError(
                f"decision_ascend_output_shape_invalid: expected (1, {len(DECISION_CLASSES)}), got {logits.shape}"
            )
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id=DECISION_CLASSES[int(np.argmax(logits[0]))],
            preprocess_ops=("raw",),
            input_size=self.input_size,
            conf_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
            fusion_mode="none",
            fallback_used=False,
            strategy_version=self.model_version,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        session, self._session = self._session, None
        if session is not None and hasattr(session, "close"):
            session.close()
