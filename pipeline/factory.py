"""Validated assembly point for replaceable Contracts v1 components."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from common.errors import ConfigError
from common.interfaces import (
    DecisionEngine,
    Detector,
    IncrementalSelector,
    Preprocessor,
    QualityEstimator,
    SceneAnalyzer,
)
from pipeline.router import StaticDetectorRouter
from pipeline.v1_controller import V1Pipeline


@dataclass(frozen=True, slots=True)
class PipelineComponents:
    """Concrete module implementations supplied by the six project roles."""

    preprocessor: Preprocessor
    scene_analyzer: SceneAnalyzer
    quality_estimator: QualityEstimator
    decision_engine: DecisionEngine
    detectors: Mapping[str, Detector]
    incremental_selector: IncrementalSelector
    default_detector_id: str = "baseline"
    backend: str = "cpu"

    def __post_init__(self) -> None:
        checks = (
            ("preprocessor", self.preprocessor, Preprocessor),
            ("scene_analyzer", self.scene_analyzer, SceneAnalyzer),
            ("quality_estimator", self.quality_estimator, QualityEstimator),
            ("decision_engine", self.decision_engine, DecisionEngine),
            ("incremental_selector", self.incremental_selector, IncrementalSelector),
        )
        for name, component, protocol in checks:
            if not isinstance(component, protocol):
                raise ConfigError(f"{name} does not implement {protocol.__name__}")

        detectors = dict(self.detectors)
        if not detectors:
            raise ConfigError("detectors must not be empty")
        for registry_key, detector in detectors.items():
            if not isinstance(registry_key, str) or not registry_key:
                raise ConfigError("detector registry keys must be non-empty strings")
            if not isinstance(detector, Detector):
                raise ConfigError(f"detector {registry_key!r} does not implement Detector")
            if detector.detector_id != registry_key:
                raise ConfigError(
                    f"detector registry key {registry_key!r} does not match "
                    f"detector_id {detector.detector_id!r}"
                )
        if self.default_detector_id not in detectors:
            raise ConfigError("default_detector_id must exist in detectors")
        if not isinstance(self.backend, str) or not self.backend:
            raise ConfigError("backend must be a non-empty string")

        object.__setattr__(self, "detectors", MappingProxyType(detectors))


def build_pipeline(components: PipelineComponents) -> V1Pipeline:
    """Build the official runtime without making teammates edit the controller."""

    return V1Pipeline(
        preprocessor=components.preprocessor,
        scene_analyzer=components.scene_analyzer,
        quality_estimator=components.quality_estimator,
        decision_engine=components.decision_engine,
        detector_router=StaticDetectorRouter(components.detectors),
        incremental_selector=components.incremental_selector,
        default_detector_id=components.default_detector_id,
        backend=components.backend,
    )
