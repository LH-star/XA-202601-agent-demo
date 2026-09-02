"""Ascend OM implementation of the public scene-analysis Contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from common.contracts import ImageInput, SceneLabel, SceneResult
from common.errors import BackendUnavailable, RecoverableModelError
from deployment.ascend.runtime import AscendModelSession, AscendRuntime
from scene_understanding.numpy_preprocessing import scene_to_nchw_float32


_SCENE_LABELS = (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)


class AscendSceneAnalyzer:
    """Infer the four supervised scenes through a static Ascend OM model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str = "scene_v1",
        device_id: int = 0,
        runtime: AscendRuntime | None = None,
        session_factory: Callable[..., Any] = AscendModelSession,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        self.model_path = Path(model_path)
        self.model_version = model_version.strip()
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
            raise BackendUnavailable(f"unable to initialize Ascend scene model: {exc}") from exc

    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        if self._closed or self._session is None:
            raise BackendUnavailable("Ascend scene model is closed")
        try:
            outputs = self._session.run(scene_to_nchw_float32(item.image))
        except RecoverableModelError:
            raise
        except Exception as exc:
            raise RecoverableModelError(f"scene_ascend_inference_failed: {exc}") from exc
        if len(outputs) != 1:
            raise RecoverableModelError(f"scene_ascend_output_count_invalid: expected 1, got {len(outputs)}")
        logits = np.asarray(outputs[0], dtype=np.float32)
        if logits.shape != (1, len(_SCENE_LABELS)) or not np.isfinite(logits).all():
            raise RecoverableModelError(
                f"scene_ascend_output_shape_invalid: expected (1, {len(_SCENE_LABELS)}), got {logits.shape}"
            )
        shifted = logits[0] - np.max(logits[0])
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        predicted_index = int(np.argmax(probabilities))
        return SceneResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            scene_label=_SCENE_LABELS[predicted_index],
            sensor_type=item.meta.sensor_type,
            scene_confidence=float(probabilities[predicted_index]),
            model_version=self.model_version,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        session, self._session = self._session, None
        if session is not None and hasattr(session, "close"):
            session.close()
