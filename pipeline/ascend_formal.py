"""Verified Ascend 310B4 assembly for the Contracts v1 online pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import hashlib
import numpy as np
from PIL import Image, UnidentifiedImageError

from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split
from common.errors import ConfigError
from common.errors import InputError
from decision.quality_baseline import BasicQualityEstimator
from detection.baseline import BaselineDetector
from deployment.ascend.lazy_detector import LazyAscendYoloDetector
from deployment.ascend.partition_detector import ClassPartitionDetector
from deployment.ascend.runtime import AscendRuntime
from incremental.buffer import IncrementalBuffer
from pipeline.factory import PipelineComponents, build_pipeline
from pipeline.preprocessing import SensorAwarePreprocessor
from pipeline.v1_controller import V1Pipeline


class AscendFormalPipeline:
    """Expose V1Pipeline while owning board-specific resources for deterministic cleanup."""

    def __init__(self, pipeline: V1Pipeline, closeables: tuple[object, ...]) -> None:
        self._pipeline = pipeline
        self._closeables = closeables
        self._closed = False

    def run(self, *args: Any, **kwargs: Any):
        if self._closed:
            raise ConfigError("Ascend formal pipeline is closed")
        return self._pipeline.run(*args, **kwargs)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for component in reversed(self._closeables):
            close = getattr(component, "close", None)
            if callable(close):
                close()


def _model_path(value: str | Path, name: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise ConfigError(f"{name} OM model does not exist: {path}")
    return path


def load_ascend_image_input(image_path: str | Path, sensor_type: SensorType | str) -> ImageInput:
    """Load one image with caller-supplied sensor metadata and no scene filename hint."""

    path = Path(image_path).resolve()
    if not path.is_file():
        raise InputError(f"image does not exist: {path}")
    try:
        normalized_sensor = str(sensor_type).upper()
        sensor = SensorType.UNKNOWN if normalized_sensor == "AUTO" else (
            sensor_type if isinstance(sensor_type, SensorType) else SensorType(normalized_sensor)
        )
    except ValueError as exc:
        raise ConfigError("sensor_type must be IR, SAR, UNKNOWN, or AUTO") from exc
    try:
        image = np.asarray(Image.open(path).convert("L"))
    except (OSError, UnidentifiedImageError) as exc:
        raise InputError(f"unable to read image: {path}") from exc
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    height, width = image.shape[:2]
    return ImageInput(
        meta=FrameMeta(
            frame_id=path.stem,
            image_path=path,
            label_path=None,
            sensor_type=sensor,
            scene_label=SceneLabel.UNKNOWN,
            split=Split.TEST,
            width=width,
            height=height,
            sha256=digest,
            process_version="raw",
        ),
        image=image,
    )


def build_ascend_pipeline(
    *,
    scene_model: str | Path,
    decision_model: str | Path,
    det_ir_model: str | Path,
    det_sar_model: str | Path,
    det_ir_old_model: str | Path | None = None,
    det_sar_old_model: str | Path | None = None,
    sensor_model: str | Path | None = None,
    class_count: int = 4,
    device_id: int = 0,
    scene_version: str = "scene_v1@1.0.0",
    decision_version: str = "decision_v1@1.0.0",
    det_ir_version: str = "det_ir_v1@1.0.0",
    det_sar_version: str = "det_sar_v1@1.0.0",
    det_ir_old_version: str = "det_ir_opt_v1@1.0.0",
    det_sar_old_version: str = "det_sar_opt_v1@1.0.0",
    sensor_version: str = "sensor_v1@1.0.0",
    confidence_threshold: float = 0.25,
    nms_threshold: float = 0.45,
    sensor_minimum_confidence: float = 0.75,
    ir_process_mode: str = "raw",
    sar_process_mode: str = "raw",
    scene_factory: Callable[..., Any] | None = None,
    decision_factory: Callable[..., Any] | None = None,
    detector_factory: Callable[..., Any] | None = None,
    sensor_factory: Callable[..., Any] | None = None,
    runtime_factory: Callable[..., Any] = AscendRuntime,
) -> AscendFormalPipeline:
    """Assemble verified static OMs without a CPU/ONNX fallback path."""

    if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count <= 0:
        raise ConfigError("class_count must be a positive integer")
    if sensor_model is None and sensor_factory is not None:
        raise ConfigError("sensor_factory requires sensor_model")
    if (det_ir_old_model is None) != (det_sar_old_model is None):
        raise ConfigError("det_ir_old_model and det_sar_old_model must be supplied together")
    paths = {
        "scene": _model_path(scene_model, "scene"),
        "decision": _model_path(decision_model, "decision"),
        "det_ir": _model_path(det_ir_model, "det_ir"),
        "det_sar": _model_path(det_sar_model, "det_sar"),
    }
    fused = det_ir_old_model is not None
    if fused:
        paths["det_ir_old"] = _model_path(det_ir_old_model, "det_ir_old")
        paths["det_sar_old"] = _model_path(det_sar_old_model, "det_sar_old")
    if sensor_model is not None:
        paths["sensor"] = _model_path(sensor_model, "sensor")
    if scene_factory is None:
        from deployment.ascend.scene_adapter import AscendSceneAnalyzer

        scene_factory = AscendSceneAnalyzer
    if decision_factory is None:
        from deployment.ascend.decision_adapter import AscendDecisionEngine

        decision_factory = AscendDecisionEngine
    if sensor_model is not None and sensor_factory is None:
        from deployment.ascend.sensor_adapter import AscendSensorResolver

        sensor_factory = AscendSensorResolver

    runtime = runtime_factory(device_id=device_id)
    closeables: list[object] = [runtime]
    try:
        sensor_resolver = None
        if sensor_factory is not None:
            sensor_resolver = sensor_factory(
                paths["sensor"],
                model_version=sensor_version,
                minimum_confidence=sensor_minimum_confidence,
                device_id=device_id,
                runtime=runtime,
            )
            closeables.append(sensor_resolver)
        scene = scene_factory(paths["scene"], model_version=scene_version, device_id=device_id, runtime=runtime)
        closeables.append(scene)
        decision = decision_factory(
            paths["decision"],
            model_version=decision_version,
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
            device_id=device_id,
            runtime=runtime,
        )
        closeables.append(decision)
        detectors = {"baseline": BaselineDetector(class_count, detector_id="baseline")}
        for sensor, new_version in (("ir", det_ir_version), ("sar", det_sar_version)):
            new_detector = LazyAscendYoloDetector(
                paths[f"det_{sensor}"], model_version=new_version, detector_id=f"det_{sensor}", class_count=class_count,
                device_id=device_id, runtime=runtime, detector_factory=detector_factory,
            )
            if not fused:
                detectors[f"det_{sensor}"] = new_detector
                continue
            old_detector = LazyAscendYoloDetector(
                paths[f"det_{sensor}_old"],
                model_version=det_ir_old_version if sensor == "ir" else det_sar_old_version,
                detector_id=f"det_{sensor}_old",
                class_count=4,
                device_id=device_id,
                runtime=runtime,
                detector_factory=detector_factory,
            )
            detectors[f"det_{sensor}"] = ClassPartitionDetector(
                old_detector,
                new_detector,
                nms_threshold=nms_threshold,
                detector_id=f"det_{sensor}",
            )
        closeables.extend(detectors.values())
        pipeline = build_pipeline(
            PipelineComponents(
                preprocessor=SensorAwarePreprocessor(ir_mode=ir_process_mode, sar_mode=sar_process_mode),
                sensor_resolver=sensor_resolver,
                scene_analyzer=scene,
                quality_estimator=BasicQualityEstimator(),
                decision_engine=decision,
                detectors=detectors,
                incremental_selector=IncrementalBuffer(),
                default_detector_id="baseline",
                backend="ascend310b4_acl",
                require_sensor_resolution_for_unknown=True,
            )
        )
    except Exception:
        for component in reversed(closeables):
            close = getattr(component, "close", None)
            if callable(close):
                close()
        raise
    return AscendFormalPipeline(pipeline, tuple(closeables))
