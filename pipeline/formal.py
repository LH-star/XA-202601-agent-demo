"""Formal Contracts v1 assembly for locally verified scene, decision, and detectors."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Callable

from common.contracts import ImageInput, SceneLabel, SensorType
from common.errors import ConfigError
from common.interfaces import DecisionEngine, Detector, SceneAnalyzer
from decision.quality_baseline import BasicQualityEstimator
from detection.baseline import BaselineDetector
from incremental.buffer import IncrementalBuffer
from pipeline.factory import PipelineComponents, build_pipeline
from pipeline.model_registry import ModelArtifact, ModelRegistry, load_model_registry
from pipeline.preprocessing import IdentityPreprocessor
from pipeline.v1_controller import V1Pipeline


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_FORMAL_RESOURCES = {
    "scene_v1": "scene",
    "decision_v1": "decision",
    "det_ir_v1": "detection",
    "det_sar_v1": "detection",
}
_HYBRID_ONNX_RESOURCES = {
    "scene_v1_onnx": "scene",
    "decision_v1_onnx": "decision",
    "det_ir_v1": "detection",
    "det_sar_v1": "detection",
}
_ONNX_RESOURCES = {
    "scene_v1_onnx": "scene",
    "decision_v1_onnx": "decision",
    "det_ir_v1_onnx": "detection",
    "det_sar_v1_onnx": "detection",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_identity(resource: ModelArtifact, *, logical_model_id: str | None = None) -> str:
    return f"{logical_model_id or resource.model_id}@{resource.version}"


def _verified_artifact(
    registry: ModelRegistry,
    model_id: str,
    expected_module: str,
    artifact_root: Path,
) -> tuple[ModelArtifact, Path]:
    resource = registry.get(model_id)
    if resource.module != expected_module:
        raise ConfigError(
            f"formal model {model_id} must belong to {expected_module}, got {resource.module}"
        )
    if resource.sha256 is None:
        raise ConfigError(f"formal model {model_id} must declare sha256")
    artifact_path = (artifact_root / resource.artifact_path).resolve()
    if not artifact_path.is_file():
        raise ConfigError(f"formal model artifact does not exist: {artifact_path}")
    actual_sha256 = _sha256(artifact_path)
    if actual_sha256 != resource.sha256:
        raise ConfigError(f"sha256 mismatch for formal model {model_id}")
    return resource, artifact_path


def _detector_input_size(resource: ModelArtifact) -> int:
    if resource.input_size is None:
        raise ConfigError(f"formal detector {resource.model_id} must declare input_size")
    width, height = resource.input_size
    if width != height:
        raise ConfigError(f"formal detector {resource.model_id} input_size must be square")
    return width


def load_formal_image_input(
    image_path: str | Path,
    sensor_type: SensorType | str,
) -> ImageInput:
    """Load a frame with trusted sensor metadata and no filename-derived scene label."""
    try:
        sensor = sensor_type if isinstance(sensor_type, SensorType) else SensorType(str(sensor_type).upper())
    except ValueError as exc:
        raise ConfigError("sensor_type must be IR, SAR, or UNKNOWN") from exc
    from pipeline.controller import load_v1_image_input

    loaded = load_v1_image_input(image_path)
    return ImageInput(
        meta=replace(
            loaded.meta,
            sensor_type=sensor,
            scene_label=SceneLabel.UNKNOWN,
        ),
        image=loaded.image,
    )


def build_formal_pipeline(
    *,
    registry_path: str | Path | None = None,
    artifact_root: str | Path = REPOSITORY_ROOT,
    device: str = "cpu",
    class_count: int = 4,
    runtime: str = "pytorch",
    scene_analyzer_factory: Callable[..., SceneAnalyzer] | None = None,
    decision_engine_factory: Callable[..., DecisionEngine] | None = None,
    scene_onnx_analyzer_factory: Callable[..., SceneAnalyzer] | None = None,
    decision_onnx_engine_factory: Callable[..., DecisionEngine] | None = None,
    detector_factory: Callable[..., Detector] | None = None,
    onnx_detector_factory: Callable[..., Detector] | None = None,
) -> V1Pipeline:
    """Build the local formal path only after all registered artifacts verify.

    The baseline detector remains an explicit fallback for unknown sensor data.
    It is not selected for normal known IR/SAR formal runs.
    """
    if not isinstance(device, str) or not device.strip():
        raise ConfigError("device must be a non-empty string")
    if isinstance(class_count, bool) or not isinstance(class_count, int) or class_count <= 0:
        raise ConfigError("class_count must be a positive integer")
    if runtime not in {"pytorch", "hybrid_onnx", "onnx"}:
        raise ConfigError("runtime must be pytorch, hybrid_onnx, or onnx")

    registry = load_model_registry(
        REPOSITORY_ROOT / "configs" / "model_registry.yaml" if registry_path is None else registry_path
    )
    root = Path(artifact_root).resolve()
    required_resources = {
        "pytorch": _FORMAL_RESOURCES,
        "hybrid_onnx": _HYBRID_ONNX_RESOURCES,
        "onnx": _ONNX_RESOURCES,
    }[runtime]
    resources = {
        model_id: _verified_artifact(registry, model_id, module, root)
        for model_id, module in required_resources.items()
    }
    scene_resource, scene_weight = resources[
        "scene_v1" if runtime == "pytorch" else "scene_v1_onnx"
    ]
    decision_resource, decision_weight = resources[
        "decision_v1" if runtime == "pytorch" else "decision_v1_onnx"
    ]
    ir_resource, ir_weight = resources["det_ir_v1" if runtime != "onnx" else "det_ir_v1_onnx"]
    sar_resource, sar_weight = resources["det_sar_v1" if runtime != "onnx" else "det_sar_v1_onnx"]

    if runtime == "pytorch":
        if scene_analyzer_factory is None:
            from scene_understanding.adapter import PixelSceneAnalyzer

            scene_analyzer_factory = PixelSceneAnalyzer
        if decision_engine_factory is None:
            from decision.adapter import LearnedDecisionEngine

            decision_engine_factory = LearnedDecisionEngine
    else:
        if scene_onnx_analyzer_factory is None:
            from scene_understanding.onnx_adapter import OnnxSceneAnalyzer

            scene_onnx_analyzer_factory = OnnxSceneAnalyzer
        if decision_onnx_engine_factory is None:
            from decision.onnx_adapter import OnnxDecisionEngine

            decision_onnx_engine_factory = OnnxDecisionEngine
    if runtime != "onnx" and detector_factory is None:
        from detection.yolo_backend import YoloDetector

        detector_factory = YoloDetector
    if runtime == "onnx" and onnx_detector_factory is None:
        from detection.onnx_backend import OnnxYoloDetector

        onnx_detector_factory = OnnxYoloDetector

    if runtime == "pytorch":
        assert scene_analyzer_factory is not None
        assert decision_engine_factory is not None
        scene_analyzer = scene_analyzer_factory(
            scene_weight,
            device=device,
            model_version=_model_identity(scene_resource),
        )
        decision_engine = decision_engine_factory(
            decision_weight,
            device=device,
            model_version=_model_identity(decision_resource),
        )
    else:
        assert scene_onnx_analyzer_factory is not None
        assert decision_onnx_engine_factory is not None
        scene_analyzer = scene_onnx_analyzer_factory(
            scene_weight,
            model_version=_model_identity(scene_resource, logical_model_id="scene_v1"),
        )
        decision_engine = decision_onnx_engine_factory(
            decision_weight,
            model_version=_model_identity(decision_resource, logical_model_id="decision_v1"),
        )
    if runtime == "onnx":
        assert onnx_detector_factory is not None
        detectors = {
            "baseline": BaselineDetector(class_count, detector_id="baseline"),
            "det_ir": onnx_detector_factory(
                ir_weight,
                detector_id="det_ir",
                model_version=_model_identity(ir_resource, logical_model_id="det_ir_v1"),
                model_input_size=_detector_input_size(ir_resource),
                class_count=class_count,
            ),
            "det_sar": onnx_detector_factory(
                sar_weight,
                detector_id="det_sar",
                model_version=_model_identity(sar_resource, logical_model_id="det_sar_v1"),
                model_input_size=_detector_input_size(sar_resource),
                class_count=class_count,
            ),
        }
    else:
        assert detector_factory is not None
        detectors = {
            "baseline": BaselineDetector(class_count, detector_id="baseline"),
            "det_ir": detector_factory(
                ir_weight,
                detector_id="det_ir",
                model_version=_model_identity(ir_resource),
                device=device,
                model_input_size=_detector_input_size(ir_resource),
            ),
            "det_sar": detector_factory(
                sar_weight,
                detector_id="det_sar",
                model_version=_model_identity(sar_resource),
                device=device,
                model_input_size=_detector_input_size(sar_resource),
            ),
        }
    return build_pipeline(
        PipelineComponents(
            preprocessor=IdentityPreprocessor(),
            scene_analyzer=scene_analyzer,
            quality_estimator=BasicQualityEstimator(),
            decision_engine=decision_engine,
            detectors=detectors,
            incremental_selector=IncrementalBuffer(),
            default_detector_id="baseline",
            backend={
                "pytorch": "cpu_pytorch",
                "hybrid_onnx": "cpu_hybrid_onnx_pytorch",
                "onnx": "cpu_onnxruntime",
            }[runtime],
        )
    )
