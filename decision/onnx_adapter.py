"""ONNX Runtime implementation of the public decision-policy Contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.contracts import QualityResult, SceneResult, SensorType, StrategyResult
from common.errors import BackendUnavailable, RecoverableModelError
from decision.model import DECISION_CLASSES, build_decision_features
from deployment.onnx_runtime_backend import ONNXRuntimeBackend


class OnnxDecisionEngine:
    """Request a detector using the exported decision-policy ONNX model."""

    def __init__(self, model_path: str | Path, *, model_version: str = "decision_v1") -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        self.model_path = Path(model_path)
        self.model_version = model_version.strip()
        try:
            self.runtime = ONNXRuntimeBackend(self.model_path)
        except Exception as exc:
            raise BackendUnavailable(f"unable to load decision ONNX model: {exc}") from exc

    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        if scene.sensor_type is SensorType.UNKNOWN:
            return StrategyResult(
                frame_id=scene.frame_id,
                trace_id=scene.trace_id,
                detector_id="baseline",
                preprocess_ops=("raw",),
                input_size=(640, 512),
                conf_threshold=0.25,
                nms_threshold=0.45,
                fusion_mode="none",
                fallback_used=True,
                strategy_version=self.model_version,
                warnings=("unknown_sensor",),
            )
        input_value = (
            build_decision_features(scene, quality)
            .unsqueeze(0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        try:
            outputs = self.runtime.run(input_value)
            logits = np.asarray(outputs[0], dtype=np.float32)
        except Exception as exc:
            raise RecoverableModelError(f"decision_onnx_inference_failed: {exc}") from exc
        if logits.shape != (1, len(DECISION_CLASSES)):
            raise RecoverableModelError(
                f"decision_onnx_output_shape_invalid: expected (1, {len(DECISION_CLASSES)}), got {logits.shape}"
            )
        predicted_index = int(np.argmax(logits[0]))
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id=DECISION_CLASSES[predicted_index],
            preprocess_ops=("raw",),
            input_size=(640, 512),
            conf_threshold=0.25,
            nms_threshold=0.45,
            fusion_mode="none",
            fallback_used=False,
            strategy_version=self.model_version,
        )
