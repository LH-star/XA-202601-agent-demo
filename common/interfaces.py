"""Structural module interfaces for Contracts v1."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from common.contracts import (
    DetectionRequest,
    DetectionResult,
    ImageInput,
    IncrementalEvaluationResult,
    IncrementalSelectionResult,
    QualityResult,
    SceneResult,
    SensorResolutionResult,
    StrategyResult,
)


@runtime_checkable
class Preprocessor(Protocol):
    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        """Return an image while preserving its FrameMeta identity."""


@runtime_checkable
class SensorResolver(Protocol):
    def resolve(self, item: ImageInput, trace_id: str) -> SensorResolutionResult:
        """Classify an anonymous image as IR or SAR from pixels."""


@runtime_checkable
class SceneAnalyzer(Protocol):
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        """Infer scene and sensor metadata for one online frame."""


@runtime_checkable
class QualityEstimator(Protocol):
    def assess(self, item: ImageInput, trace_id: str) -> QualityResult:
        """Estimate non-supervisory image quality attributes."""


@runtime_checkable
class DecisionEngine(Protocol):
    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        """Choose an ordered preprocessing and detector strategy."""


@runtime_checkable
class Detector(Protocol):
    @property
    def detector_id(self) -> str:
        """Return the stable identifier of this concrete detector."""

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        """Produce original-image xyxy detections for one request."""


@runtime_checkable
class DetectorRouter(Protocol):
    def resolve(self, detector_id: str) -> Detector:
        """Resolve a requested detector identifier without interpreting strategy details."""


@runtime_checkable
class IncrementalSelector(Protocol):
    def select(self, item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult:
        """Select one online sample as an incremental-learning candidate."""


@runtime_checkable
class IncrementalEvaluator(Protocol):
    def evaluate(
        self,
        base_model_version: str,
        candidate_model_version: str,
        stage: str,
    ) -> IncrementalEvaluationResult:
        """Evaluate an offline incremental model candidate."""
