"""Immutable interfaces shared by all functional models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common.errors import ContractError


def _unit(name: str, value: float) -> None:
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ContractError(f"{name} must be within [0, 1]")


@dataclass(frozen=True)
class ImageInput:
    image_id: str
    image: np.ndarray
    source_path: Path
    sensor_hint: str | None = None

    def __post_init__(self) -> None:
        if not self.image_id:
            raise ContractError("image_id must not be empty")
        if not isinstance(self.image, np.ndarray) or self.image.ndim not in (2, 3):
            raise ContractError("image must be a 2D or 3D NumPy array")


@dataclass(frozen=True)
class SceneResult:
    scene_type: str
    sensor_type: str
    infrared_quality: float
    sar_quality: float
    noise_level: float
    interference_level: float
    confidence: float
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.scene_type not in {"air", "sea", "urban", "forest", "unknown"}:
            raise ContractError("unsupported scene_type")
        if self.sensor_type not in {"ir", "sar", "unknown"}:
            raise ContractError("unsupported sensor_type")
        for name in (
            "infrared_quality", "sar_quality", "noise_level",
            "interference_level", "confidence",
        ):
            _unit(name, float(getattr(self, name)))


@dataclass(frozen=True)
class StrategyResult:
    preprocessing_mode: str
    detector_name: str
    input_size: tuple[int, int]
    confidence_threshold: float
    nms_threshold: float
    sensor_weight: float
    fallback_used: bool = False

    def __post_init__(self) -> None:
        if not self.detector_name or not self.preprocessing_mode:
            raise ContractError("strategy names must not be empty")
        if len(self.input_size) != 2 or min(self.input_size) <= 0:
            raise ContractError("input_size must be positive (width, height)")
        for name in ("confidence_threshold", "nms_threshold", "sensor_weight"):
            _unit(name, float(getattr(self, name)))


@dataclass(frozen=True)
class DetectionResult:
    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    inference_time: float
    model_version: str
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        boxes, scores, labels = map(np.asarray, (self.boxes, self.scores, self.labels))
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ContractError("boxes must have shape [N, 4]")
        if scores.ndim != 1 or labels.ndim != 1:
            raise ContractError("scores and labels must have shape [N]")
        if not (len(boxes) == len(scores) == len(labels)):
            raise ContractError("boxes, scores and labels must have the same length")
        if self.inference_time < 0 or not np.isfinite(self.inference_time):
            raise ContractError("inference_time must be non-negative")
        if len(scores) and (np.min(scores) < 0 or np.max(scores) > 1):
            raise ContractError("scores must be within [0, 1]")


@dataclass(frozen=True)
class PipelineResult:
    image_id: str
    scene: SceneResult
    strategy: StrategyResult
    detections: DetectionResult
    total_time: float
    end_to_end_fps: float
    trace_id: str

    def to_dict(self) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, tuple):
                return [convert(v) for v in value]
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            return value
        return convert(asdict(self))

