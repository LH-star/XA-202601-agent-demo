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
    SensorResolver,
)
from pipeline.router import StaticDetectorRouter
from pipeline.v1_controller import V1Pipeline


def validate_functional_model_assembly(
    *,
    scene_analyzer: SceneAnalyzer,
    decision_engine: DecisionEngine,
    detectors: Mapping[str, Detector],
) -> None:
    """Require three distinct competition functions at the assembly boundary."""

    missing_roles = []
    if not isinstance(scene_analyzer, SceneAnalyzer) or not callable(
        getattr(scene_analyzer, "analyze", None)
    ):
        missing_roles.append("scene_understanding")
    if not isinstance(decision_engine, DecisionEngine) or not callable(
        getattr(decision_engine, "plan", None)
    ):
        missing_roles.append("task_decision")
    if (
        not isinstance(detectors, Mapping)
        or not detectors
        or any(
            not isinstance(detector, Detector)
            or not callable(getattr(detector, "detect", None))
            or not isinstance(getattr(detector, "detector_id", None), str)
            or not detector.detector_id.strip()
            for detector in detectors.values()
        )
    ):
        missing_roles.append("target_detection")
    if missing_roles:
        roles = ", ".join(missing_roles)
        raise ConfigError(f"functional model assembly missing or invalid roles: {roles}")

    detector_instances = tuple(detectors.values())
    if (
        scene_analyzer is decision_engine
        or any(scene_analyzer is detector for detector in detector_instances)
        or any(decision_engine is detector for detector in detector_instances)
    ):
        raise ConfigError(
            "scene_understanding, task_decision, and target_detection "
            "must use different object instances"
        )


@dataclass(frozen=True, slots=True)
class PipelineComponents:
    """Concrete module implementations supplied by the six project roles."""

    preprocessor: Preprocessor
    scene_analyzer: SceneAnalyzer
    quality_estimator: QualityEstimator
    decision_engine: DecisionEngine
    detectors: Mapping[str, Detector]
    incremental_selector: IncrementalSelector
    sensor_resolver: SensorResolver | None = None
    default_detector_id: str = "baseline"
    backend: str = "cpu"
    require_sensor_resolution_for_unknown: bool = False

    def __post_init__(self) -> None:
        validate_functional_model_assembly(
            scene_analyzer=self.scene_analyzer,
            decision_engine=self.decision_engine,
            detectors=self.detectors,
        )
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
        if self.sensor_resolver is not None and not isinstance(self.sensor_resolver, SensorResolver):
            raise ConfigError("sensor_resolver does not implement SensorResolver")
        if not isinstance(self.require_sensor_resolution_for_unknown, bool):
            raise ConfigError("require_sensor_resolution_for_unknown must be a boolean")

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
        sensor_resolver=components.sensor_resolver,
        scene_analyzer=components.scene_analyzer,
        quality_estimator=components.quality_estimator,
        decision_engine=components.decision_engine,
        detector_router=StaticDetectorRouter(components.detectors),
        incremental_selector=components.incremental_selector,
        default_detector_id=components.default_detector_id,
        backend=components.backend,
        require_sensor_resolution_for_unknown=components.require_sensor_resolution_for_unknown,
    )
