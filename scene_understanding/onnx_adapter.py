"""ONNX Runtime implementation of the public scene-analysis Contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from common.contracts import ImageInput, SceneLabel, SceneResult
from common.errors import BackendUnavailable, RecoverableModelError
from deployment.onnx_runtime_backend import ONNXRuntimeBackend
from scene_understanding.preprocessing import build_scene_evaluation_transform


_SCENE_LABELS = (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)


class OnnxSceneAnalyzer:
    """Infer the four supervised scenes from pixels with CPU ONNX Runtime."""

    def __init__(self, model_path: str | Path, *, model_version: str = "scene_v1") -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        self.model_path = Path(model_path)
        self.model_version = model_version.strip()
        try:
            self.runtime = ONNXRuntimeBackend(self.model_path)
        except Exception as exc:
            raise BackendUnavailable(f"unable to load scene ONNX model: {exc}") from exc
        self.transform = build_scene_evaluation_transform()

    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        image = Image.fromarray(item.image) if isinstance(item.image, np.ndarray) else item.image
        tensor = self.transform(image).unsqueeze(0)
        input_value = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        try:
            outputs = self.runtime.run(input_value)
            logits = np.asarray(outputs[0], dtype=np.float32)
        except Exception as exc:
            raise RecoverableModelError(f"scene_onnx_inference_failed: {exc}") from exc
        if logits.shape != (1, len(_SCENE_LABELS)):
            raise RecoverableModelError(
                f"scene_onnx_output_shape_invalid: expected (1, {len(_SCENE_LABELS)}), got {logits.shape}"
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
