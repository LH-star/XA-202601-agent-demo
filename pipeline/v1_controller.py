"""Contracts v1 online pipeline orchestration."""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from uuid import uuid4

from common.contracts import (
    DeploymentTimingResult,
    DetectionRequest,
    DetectionResult,
    ImageInput,
    PipelineResult,
    QualityResult,
    SceneResult,
    SensorResolutionResult,
    SensorType,
    StrategyResult,
)
from common.errors import ConfigError, ContractError, RecoverableModelError
from common.interfaces import (
    DecisionEngine,
    Detector,
    DetectorRouter,
    IncrementalSelector,
    Preprocessor,
    QualityEstimator,
    SceneAnalyzer,
    SensorResolver,
)


class V1Pipeline:
    """Run one frame through injected Contracts v1 implementations."""

    def __init__(
        self,
        *,
        preprocessor: Preprocessor,
        sensor_resolver: SensorResolver | None = None,
        scene_analyzer: SceneAnalyzer,
        quality_estimator: QualityEstimator,
        decision_engine: DecisionEngine,
        detector_router: DetectorRouter,
        incremental_selector: IncrementalSelector,
        default_detector_id: str = "baseline",
        backend: str = "cpu",
        require_sensor_resolution_for_unknown: bool = False,
    ) -> None:
        if not default_detector_id:
            raise ContractError("default_detector_id must be non-empty")
        if not backend:
            raise ContractError("backend must be non-empty")
        if not isinstance(require_sensor_resolution_for_unknown, bool):
            raise ContractError("require_sensor_resolution_for_unknown must be a boolean")
        self.preprocessor = preprocessor
        self.sensor_resolver = sensor_resolver
        self.scene_analyzer = scene_analyzer
        self.quality_estimator = quality_estimator
        self.decision_engine = decision_engine
        self.detector_router = detector_router
        self.incremental_selector = incremental_selector
        self.default_detector_id = default_detector_id
        self.backend = backend
        self.require_sensor_resolution_for_unknown = require_sensor_resolution_for_unknown

    @staticmethod
    def _assert_result_identity(item: ImageInput, trace_id: str, result: SceneResult | QualityResult | StrategyResult) -> None:
        if result.frame_id != item.meta.frame_id:
            raise ContractError("module result frame_id must match ImageInput.meta.frame_id")
        if result.trace_id != trace_id:
            raise ContractError("module result trace_id must match pipeline trace_id")

    @staticmethod
    def _assert_preprocess_identity(original: ImageInput, processed: ImageInput) -> None:
        if processed.meta != original.meta:
            raise ContractError("preprocessor must preserve FrameMeta identity")

    @staticmethod
    def _merge_warnings(*groups: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(code for group in groups for code in group))

    @staticmethod
    def _apply_sensor_resolution(
        item: ImageInput,
        trace_id: str,
        resolution: SensorResolutionResult,
    ) -> ImageInput:
        if resolution.frame_id != item.meta.frame_id or resolution.trace_id != trace_id:
            raise ContractError("sensor resolution identity must match pipeline input")
        if resolution.sensor_type is SensorType.UNKNOWN:
            raise ContractError("sensor resolution must be IR or SAR")
        return ImageInput(replace(item.meta, sensor_type=resolution.sensor_type), item.image)

    def _resolve_detector(self, requested_detector_id: str) -> tuple[Detector, bool, str | None, str | None]:
        """Resolve explicitly; only the pipeline decides and records fallback."""
        try:
            detector = self.detector_router.resolve(requested_detector_id)
        except RecoverableModelError:
            if requested_detector_id == self.default_detector_id:
                raise
            detector = self.detector_router.resolve(self.default_detector_id)
            return detector, True, "requested_detector_unavailable", "router_fallback_used"

        resolved_detector_id = detector.detector_id
        if resolved_detector_id != requested_detector_id:
            return detector, True, "router_resolved_different_detector", "router_fallback_used"
        return detector, False, None, None

    def _detect_with_fallback(
        self,
        detector: Detector,
        item: ImageInput,
        request: DetectionRequest,
        fallback_used: bool,
        fallback_reason: str | None,
        warning: str | None,
    ) -> tuple[DetectionResult, Detector, bool, str | None, str | None]:
        try:
            return detector.detect(item, request), detector, fallback_used, fallback_reason, warning
        except RecoverableModelError:
            if detector.detector_id == self.default_detector_id:
                raise
            fallback_detector = self.detector_router.resolve(self.default_detector_id)
            detections = fallback_detector.detect(item, request)
            return (
                detections,
                fallback_detector,
                True,
                "requested_detector_failed",
                "detector_fallback_used",
            )

    def run(self, item: ImageInput, trace_id: str | None = None) -> PipelineResult:
        if not isinstance(item, ImageInput):
            raise ContractError("item must be an ImageInput")
        trace = trace_id or str(uuid4())
        if not trace:
            raise ContractError("trace_id must be non-empty")

        total_started = perf_counter()
        stage_times_ms: dict[str, float] = {}
        working_item = item
        sensor_resolution: SensorResolutionResult | None = None

        if item.meta.sensor_type is SensorType.UNKNOWN:
            if self.sensor_resolver is None:
                if self.require_sensor_resolution_for_unknown:
                    raise ConfigError("anonymous sensor input requires a configured sensor resolver")
            else:
                stage_started = perf_counter()
                sensor_resolution = self.sensor_resolver.resolve(item, trace)
                stage_times_ms["sensor_resolution"] = (perf_counter() - stage_started) * 1000.0
                if not isinstance(sensor_resolution, SensorResolutionResult):
                    raise ContractError("sensor_resolver must return a SensorResolutionResult")
                working_item = self._apply_sensor_resolution(item, trace, sensor_resolution)

        stage_started = perf_counter()
        scene = self.scene_analyzer.analyze(working_item, trace)
        stage_times_ms["scene"] = (perf_counter() - stage_started) * 1000.0
        self._assert_result_identity(working_item, trace, scene)
        if sensor_resolution is not None and scene.sensor_type is not working_item.meta.sensor_type:
            raise ContractError("scene analyzer sensor_type must match resolved sensor")

        stage_started = perf_counter()
        quality = self.quality_estimator.assess(working_item, trace)
        stage_times_ms["quality"] = (perf_counter() - stage_started) * 1000.0
        self._assert_result_identity(working_item, trace, quality)

        stage_started = perf_counter()
        strategy = self.decision_engine.plan(scene, quality)
        stage_times_ms["decision"] = (perf_counter() - stage_started) * 1000.0
        self._assert_result_identity(item, trace, strategy)

        stage_started = perf_counter()
        processed = self.preprocessor.process(working_item, strategy.preprocess_ops)
        stage_times_ms["preprocessing"] = (perf_counter() - stage_started) * 1000.0
        if not isinstance(processed, ImageInput):
            raise ContractError("preprocessor must return an ImageInput")
        self._assert_preprocess_identity(working_item, processed)

        stage_started = perf_counter()
        detector, fallback_used, fallback_reason, warning = self._resolve_detector(strategy.detector_id)
        stage_times_ms["routing"] = (perf_counter() - stage_started) * 1000.0

        request = DetectionRequest(
            frame_id=working_item.meta.frame_id,
            trace_id=trace,
            input_size=strategy.input_size,
            conf_threshold=strategy.conf_threshold,
            nms_threshold=strategy.nms_threshold,
        )
        stage_started = perf_counter()
        detections, detector, fallback_used, fallback_reason, warning = self._detect_with_fallback(
            detector,
            processed,
            request,
            fallback_used,
            fallback_reason,
            warning,
        )
        stage_times_ms["detection"] = (perf_counter() - stage_started) * 1000.0
        if detections.frame_id != working_item.meta.frame_id or detections.trace_id != trace:
            raise ContractError("detection result identity must match pipeline input")

        stage_started = perf_counter()
        selection = self.incremental_selector.select(processed, detections)
        stage_times_ms["incremental"] = (perf_counter() - stage_started) * 1000.0
        if selection.frame_id != working_item.meta.frame_id or selection.trace_id != trace:
            raise ContractError("incremental selection identity must match pipeline input")

        total_time_ms = (perf_counter() - total_started) * 1000.0
        model_versions = tuple(
            dict.fromkeys(
                (
                    sensor_resolution.model_version if sensor_resolution is not None else None,
                    scene.model_version,
                    quality.model_version,
                    strategy.strategy_version,
                    detections.model_version,
                    selection.selector_version,
                )
            )
        )
        model_versions = tuple(version for version in model_versions if version is not None)
        timing = DeploymentTimingResult(
            frame_id=working_item.meta.frame_id,
            trace_id=trace,
            backend=self.backend,
            model_versions=model_versions,
            stage_times_ms=stage_times_ms,
            total_time_ms=total_time_ms,
        )
        pipeline_warnings = (warning,) if warning is not None else ()
        warnings = self._merge_warnings(
            sensor_resolution.warnings if sensor_resolution is not None else (),
            scene.warnings,
            quality.warnings,
            strategy.warnings,
            detections.warnings,
            selection.warnings,
            timing.warnings,
            pipeline_warnings,
        )
        return PipelineResult(
            trace_id=trace,
            frame_id=working_item.meta.frame_id,
            scene=scene,
            sensor_resolution=sensor_resolution,
            quality=quality,
            strategy=strategy,
            requested_detector_id=strategy.detector_id,
            resolved_detector_id=detector.detector_id,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            detections=detections,
            incremental_selection=selection,
            timing=timing,
            warnings=warnings,
        )
