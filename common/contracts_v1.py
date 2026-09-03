"""Versioned public contracts for XA-202601 integration."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from common.errors import ContractError


CONTRACT_VERSION = "1.0"
WARNING_RE = re.compile(r"^[a-z][a-z0-9_]*$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class SensorType(str, Enum):
    IR = "IR"
    SAR = "SAR"
    UNKNOWN = "UNKNOWN"


class SceneLabel(str, Enum):
    AIR = "air"
    SEA = "sea"
    URBAN = "urban"
    FOREST = "forest"
    UNKNOWN = "unknown"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    INCREMENTAL = "incremental"


class QualityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


def _non_empty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string")


def _finite(
    name: str,
    value: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ContractError(f"{name} must be numeric")
    try:
        numeric = float(value)
    except OverflowError:
        if minimum is not None and value < minimum:
            raise ContractError(f"{name} must be >= {minimum}") from None
        if maximum is not None and value > maximum:
            raise ContractError(f"{name} must be <= {maximum}") from None
        raise ContractError(f"{name} must be finite") from None
    if not math.isfinite(numeric):
        raise ContractError(f"{name} must be finite")
    if minimum is not None and numeric < minimum:
        raise ContractError(f"{name} must be >= {minimum}")
    if maximum is not None and numeric > maximum:
        raise ContractError(f"{name} must be <= {maximum}")
    return numeric


def _warnings(values: tuple[str, ...]) -> None:
    if not isinstance(values, tuple):
        raise ContractError("warnings must be a tuple")
    if len(values) != len(set(values)):
        raise ContractError("warnings must be unique")
    if any(not isinstance(value, str) or not WARNING_RE.fullmatch(value) for value in values):
        raise ContractError("warnings must use non-empty snake_case codes")


def _enum(name: str, value: Any, enum_type: type[Enum]) -> None:
    if not isinstance(value, enum_type):
        raise ContractError(f"{name} must be a {enum_type.__name__}")


def _code(name: str, value: str) -> None:
    _non_empty(name, value)
    if not WARNING_RE.fullmatch(value):
        raise ContractError(f"{name} must use snake_case")


def _input_size(value: tuple[int, int]) -> None:
    if not isinstance(value, tuple) or len(value) != 2:
        raise ContractError("input_size must be a (width, height) tuple")
    for name, item in zip(("input_size width", "input_size height"), value):
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ContractError(f"{name} must be a positive integer")


def _model_versions(values: tuple[str, ...]) -> None:
    if not isinstance(values, tuple):
        raise ContractError("model_versions must be a tuple")
    for index, value in enumerate(values):
        _non_empty(f"model_versions[{index}]", value)


def _stage_times(values: Mapping[str, float]) -> Mapping[str, float]:
    if not isinstance(values, Mapping):
        raise ContractError("stage_times_ms must be a mapping")
    copied: dict[str, float] = {}
    for key, value in values.items():
        _code("stage_times_ms key", key)
        copied[key] = _finite(f"stage_times_ms[{key}]", value, 0.0)
    return MappingProxyType(copied)


def calculate_krr(old_map_before: float, old_map_after: float) -> float:
    """Calculate old-class knowledge retention from competition mAP50 values."""

    before = _finite("old_map_before", old_map_before, 0.0, 1.0)
    after = _finite("old_map_after", old_map_after, 0.0, 1.0)
    if before == 0.0:
        raise ContractError("old_map_before must be > 0 to calculate krr")
    return _finite("krr", after / before, 0.0)


def _krr_relative_tolerance(*values: float) -> float:
    """Preserve strict float checks while honoring NumPy scalar precision."""

    tolerance = 1e-9
    for value in values:
        if isinstance(value, np.floating):
            tolerance = max(tolerance, float(np.finfo(value.dtype).eps))
    return tolerance


def _fixed_six(value: float) -> str:
    """Format a score deterministically without preserving signed zero."""

    numeric = float(value)
    if numeric == 0.0:
        numeric = 0.0
    return f"{numeric:.6f}"


@dataclass(frozen=True, slots=True)
class FrameMeta:
    frame_id: str
    image_path: Path
    label_path: Path | None
    sensor_type: SensorType
    scene_label: SceneLabel
    split: Split
    width: int
    height: int
    sha256: str | None
    process_version: str
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        if not isinstance(self.image_path, Path):
            raise ContractError("image_path must be a Path")
        if self.label_path is not None and not isinstance(self.label_path, Path):
            raise ContractError("label_path must be a Path or None")
        _enum("sensor_type", self.sensor_type, SensorType)
        _enum("scene_label", self.scene_label, SceneLabel)
        _enum("split", self.split, Split)
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width <= 0:
            raise ContractError("width must be a positive integer")
        if isinstance(self.height, bool) or not isinstance(self.height, int) or self.height <= 0:
            raise ContractError("height must be a positive integer")
        if self.sha256 is not None and not SHA256_RE.fullmatch(self.sha256):
            raise ContractError("sha256 must be a 64-character hexadecimal digest or None")
        _non_empty("process_version", self.process_version)


@dataclass(frozen=True, slots=True)
class ImageInput:
    meta: FrameMeta
    image: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.meta, FrameMeta):
            raise ContractError("meta must be a FrameMeta")
        if not isinstance(self.image, np.ndarray) or self.image.ndim not in (2, 3):
            raise ContractError("image must be a 2D or 3D NumPy array")


@dataclass(frozen=True, slots=True)
class SensorResolutionResult:
    """Pixel-based IR/SAR routing decision for an otherwise anonymous frame."""

    frame_id: str
    trace_id: str
    sensor_type: SensorType
    sensor_confidence: float
    model_version: str
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        _enum("sensor_type", self.sensor_type, SensorType)
        if self.sensor_type is SensorType.UNKNOWN:
            raise ContractError("sensor resolution must be IR or SAR")
        _finite("sensor_confidence", self.sensor_confidence, 0.0, 1.0)
        _non_empty("model_version", self.model_version)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class SceneResult:
    frame_id: str
    trace_id: str
    scene_label: SceneLabel
    sensor_type: SensorType
    scene_confidence: float
    model_version: str
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        _enum("scene_label", self.scene_label, SceneLabel)
        _enum("sensor_type", self.sensor_type, SensorType)
        _finite("scene_confidence", self.scene_confidence, 0.0, 1.0)
        _non_empty("model_version", self.model_version)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class QualityResult:
    frame_id: str
    trace_id: str
    blur_score: float
    contrast_score: float
    noise_score: float
    brightness_score: float
    quality_level: QualityLevel
    model_version: str
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        for name in ("blur_score", "contrast_score", "noise_score", "brightness_score"):
            _finite(name, getattr(self, name), 0.0, 1.0)
        _enum("quality_level", self.quality_level, QualityLevel)
        _non_empty("model_version", self.model_version)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class SceneDescriptionResult:
    frame_id: str
    trace_id: str
    scene_label: SceneLabel
    sensor_type: SensorType
    scene_confidence: float
    quality_level: QualityLevel
    blur_score: float
    contrast_score: float
    noise_score: float
    brightness_score: float
    weather: str
    description: str
    scene_model_version: str
    quality_model_version: str
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    @staticmethod
    def canonical_description(
        *,
        scene_label: SceneLabel,
        sensor_type: SensorType,
        scene_confidence: float,
        quality_level: QualityLevel,
        blur_score: float,
        contrast_score: float,
        noise_score: float,
        brightness_score: float,
    ) -> str:
        """Return the only text representation allowed by this contract."""

        return (
            f"scene={scene_label.value}; sensor={sensor_type.value}; "
            f"scene_confidence={_fixed_six(scene_confidence)}; "
            f"quality={quality_level.value}; "
            f"blur={_fixed_six(blur_score)}; "
            f"contrast={_fixed_six(contrast_score)}; "
            f"noise={_fixed_six(noise_score)}; "
            f"brightness={_fixed_six(brightness_score)}; weather=unknown"
        )

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        _enum("scene_label", self.scene_label, SceneLabel)
        _enum("sensor_type", self.sensor_type, SensorType)
        _finite("scene_confidence", self.scene_confidence, 0.0, 1.0)
        _enum("quality_level", self.quality_level, QualityLevel)
        for name in (
            "blur_score",
            "contrast_score",
            "noise_score",
            "brightness_score",
        ):
            _finite(name, getattr(self, name), 0.0, 1.0)
        if self.weather != "unknown":
            raise ContractError("weather must be unknown without supervised labels")
        _non_empty("description", self.description)
        expected_description = self.canonical_description(
            scene_label=self.scene_label,
            sensor_type=self.sensor_type,
            scene_confidence=self.scene_confidence,
            quality_level=self.quality_level,
            blur_score=self.blur_score,
            contrast_score=self.contrast_score,
            noise_score=self.noise_score,
            brightness_score=self.brightness_score,
        )
        if self.description != expected_description:
            raise ContractError(
                "description must match the canonical structured scene and quality fields"
            )
        _non_empty("scene_model_version", self.scene_model_version)
        _non_empty("quality_model_version", self.quality_model_version)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class StrategyResult:
    frame_id: str
    trace_id: str
    detector_id: str
    preprocess_ops: tuple[str, ...]
    input_size: tuple[int, int]
    conf_threshold: float
    nms_threshold: float
    fusion_mode: str
    fallback_used: bool
    strategy_version: str
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        _code("detector_id", self.detector_id)
        if not isinstance(self.preprocess_ops, tuple):
            raise ContractError("preprocess_ops must be a tuple")
        for index, operation in enumerate(self.preprocess_ops):
            _code(f"preprocess_ops[{index}]", operation)
        _input_size(self.input_size)
        _finite("conf_threshold", self.conf_threshold, 0.0, 1.0)
        _finite("nms_threshold", self.nms_threshold, 0.0, 1.0)
        _code("fusion_mode", self.fusion_mode)
        if not isinstance(self.fallback_used, bool):
            raise ContractError("fallback_used must be a boolean")
        _non_empty("strategy_version", self.strategy_version)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class DetectionRequest:
    frame_id: str
    trace_id: str
    input_size: tuple[int, int]
    conf_threshold: float
    nms_threshold: float
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        _input_size(self.input_size)
        _finite("conf_threshold", self.conf_threshold, 0.0, 1.0)
        _finite("nms_threshold", self.nms_threshold, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class DetectionResult:
    frame_id: str
    trace_id: str
    boxes: tuple[tuple[float, float, float, float], ...]
    scores: tuple[float, ...]
    labels: tuple[int, ...]
    coordinate_format: str
    model_version: str
    inference_time_ms: float
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        if not isinstance(self.boxes, tuple):
            raise ContractError("boxes must be a tuple")
        if not isinstance(self.scores, tuple) or not isinstance(self.labels, tuple):
            raise ContractError("scores and labels must be tuples")
        if not (len(self.boxes) == len(self.scores) == len(self.labels)):
            raise ContractError("boxes, scores, and labels must have the same length")
        for index, box in enumerate(self.boxes):
            if not isinstance(box, tuple) or len(box) != 4:
                raise ContractError(f"box {index} must contain exactly four values")
            for coordinate in box:
                _finite(f"box {index} coordinate", coordinate)
        for index, score in enumerate(self.scores):
            _finite(f"scores[{index}]", score, 0.0, 1.0)
        for index, label in enumerate(self.labels):
            if isinstance(label, bool) or not isinstance(label, (int, np.integer)) or label < 0:
                raise ContractError(f"labels[{index}] must be a non-negative integer")
        if self.coordinate_format != "xyxy_pixels":
            raise ContractError("coordinate_format must be xyxy_pixels")
        _non_empty("model_version", self.model_version)
        _finite("inference_time_ms", self.inference_time_ms, 0.0)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class IncrementalSelectionResult:
    frame_id: str
    trace_id: str
    selected: bool
    reason: str
    uncertainty_score: float
    selector_version: str
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        if not isinstance(self.selected, bool):
            raise ContractError("selected must be a boolean")
        _code("reason", self.reason)
        _finite("uncertainty_score", self.uncertainty_score, 0.0, 1.0)
        _non_empty("selector_version", self.selector_version)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class IncrementalEvaluationResult:
    evaluation_id: str
    stage: str
    base_model_version: str
    candidate_model_version: str
    method: str
    old_map_before: float
    old_map_after: float
    krr: float
    new_map: float
    update_time_ms: float
    promoted: bool
    rejection_reason: str | None
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("evaluation_id", self.evaluation_id)
        _non_empty("stage", self.stage)
        _non_empty("base_model_version", self.base_model_version)
        _non_empty("candidate_model_version", self.candidate_model_version)
        _code("method", self.method)
        expected_krr = calculate_krr(self.old_map_before, self.old_map_after)
        krr = _finite("krr", self.krr, 0.0)
        rel_tol = _krr_relative_tolerance(
            self.old_map_before,
            self.old_map_after,
            self.krr,
        )
        if not math.isclose(krr, expected_krr, rel_tol=rel_tol, abs_tol=1e-12):
            raise ContractError(
                "krr must equal old_map_after / old_map_before "
                f"(expected {expected_krr!r})"
            )
        _finite("new_map", self.new_map, 0.0, 1.0)
        _finite("update_time_ms", self.update_time_ms, 0.0)
        if not isinstance(self.promoted, bool):
            raise ContractError("promoted must be a boolean")
        if self.rejection_reason is not None:
            _code("rejection_reason", self.rejection_reason)
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class DeploymentTimingResult:
    frame_id: str
    trace_id: str
    backend: str
    model_versions: tuple[str, ...]
    stage_times_ms: Mapping[str, float]
    total_time_ms: float
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("frame_id", self.frame_id)
        _non_empty("trace_id", self.trace_id)
        _code("backend", self.backend)
        _model_versions(self.model_versions)
        stages = _stage_times(self.stage_times_ms)
        object.__setattr__(self, "stage_times_ms", stages)
        _finite("total_time_ms", self.total_time_ms, 0.0)
        if stages and self.total_time_ms < max(stages.values()):
            raise ContractError("total_time_ms must not be less than a stage time")
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class DeploymentBenchmarkResult:
    benchmark_id: str
    backend: str
    model_versions: tuple[str, ...]
    warmup_runs: int
    measured_runs: int
    avg_latency_ms: float
    p95_latency_ms: float
    end_to_end_fps: float
    sensor_type: SensorType = SensorType.UNKNOWN
    min_latency_ms: float | None = None
    p50_latency_ms: float | None = None
    max_latency_ms: float | None = None
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("benchmark_id", self.benchmark_id)
        _code("backend", self.backend)
        _model_versions(self.model_versions)
        _enum("sensor_type", self.sensor_type, SensorType)
        if isinstance(self.warmup_runs, bool) or not isinstance(self.warmup_runs, int) or self.warmup_runs < 0:
            raise ContractError("warmup_runs must be a non-negative integer")
        if isinstance(self.measured_runs, bool) or not isinstance(self.measured_runs, int) or self.measured_runs <= 0:
            raise ContractError("measured_runs must be a positive integer")
        if self.min_latency_ms is None:
            object.__setattr__(self, "min_latency_ms", self.avg_latency_ms)
        if self.p50_latency_ms is None:
            object.__setattr__(self, "p50_latency_ms", self.avg_latency_ms)
        if self.max_latency_ms is None:
            object.__setattr__(self, "max_latency_ms", self.p95_latency_ms)
        for name in (
            "min_latency_ms",
            "avg_latency_ms",
            "p50_latency_ms",
            "p95_latency_ms",
            "max_latency_ms",
            "end_to_end_fps",
        ):
            _finite(name, getattr(self, name), 0.0)
        if self.min_latency_ms > self.max_latency_ms:
            raise ContractError("min_latency_ms must not exceed max_latency_ms")
        if not self.min_latency_ms <= self.avg_latency_ms <= self.max_latency_ms:
            raise ContractError("avg_latency_ms must be within min/max latency")
        if not self.min_latency_ms <= self.p50_latency_ms <= self.max_latency_ms:
            raise ContractError("p50_latency_ms must be within min/max latency")
        if not self.min_latency_ms <= self.p95_latency_ms <= self.max_latency_ms:
            raise ContractError("p95_latency_ms must be within min/max latency")
        _warnings(self.warnings)


@dataclass(frozen=True, slots=True)
class PipelineResult:
    trace_id: str
    frame_id: str
    scene: SceneResult
    sensor_resolution: SensorResolutionResult | None = field(default=None, kw_only=True)
    quality: QualityResult
    strategy: StrategyResult
    requested_detector_id: str
    resolved_detector_id: str
    fallback_used: bool
    fallback_reason: str | None
    detections: DetectionResult
    incremental_selection: IncrementalSelectionResult
    timing: DeploymentTimingResult
    warnings: tuple[str, ...] = ()
    contract_version: str = field(default=CONTRACT_VERSION, init=False)

    def __post_init__(self) -> None:
        _non_empty("trace_id", self.trace_id)
        _non_empty("frame_id", self.frame_id)
        for name, value, value_type in (
            ("scene", self.scene, SceneResult),
            ("quality", self.quality, QualityResult),
            ("strategy", self.strategy, StrategyResult),
            ("detections", self.detections, DetectionResult),
            ("incremental_selection", self.incremental_selection, IncrementalSelectionResult),
            ("timing", self.timing, DeploymentTimingResult),
        ):
            if not isinstance(value, value_type):
                raise ContractError(f"{name} must be a {value_type.__name__}")
            if value.frame_id != self.frame_id:
                raise ContractError(f"{name}.frame_id must equal frame_id")
            if value.trace_id != self.trace_id:
                raise ContractError(f"{name}.trace_id must equal trace_id")
        if self.sensor_resolution is not None:
            if not isinstance(self.sensor_resolution, SensorResolutionResult):
                raise ContractError("sensor_resolution must be a SensorResolutionResult or None")
            if self.sensor_resolution.frame_id != self.frame_id:
                raise ContractError("sensor_resolution.frame_id must equal frame_id")
            if self.sensor_resolution.trace_id != self.trace_id:
                raise ContractError("sensor_resolution.trace_id must equal trace_id")
        _code("requested_detector_id", self.requested_detector_id)
        _code("resolved_detector_id", self.resolved_detector_id)
        if self.requested_detector_id != self.strategy.detector_id:
            raise ContractError("requested_detector_id must equal strategy.detector_id")
        if not isinstance(self.fallback_used, bool):
            raise ContractError("fallback_used must be a boolean")
        if self.fallback_used:
            if self.requested_detector_id == self.resolved_detector_id:
                raise ContractError("fallback_used requires a resolved detector change")
            if self.fallback_reason is None:
                raise ContractError("fallback_reason is required when fallback_used is true")
            _code("fallback_reason", self.fallback_reason)
        elif self.requested_detector_id != self.resolved_detector_id:
            raise ContractError("resolved_detector_id must equal requested_detector_id without fallback")
        elif self.fallback_reason is not None:
            raise ContractError("fallback_reason must be None without fallback")
        _warnings(self.warnings)
