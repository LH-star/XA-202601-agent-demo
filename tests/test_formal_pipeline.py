"""Tests for the formal Contracts v1 component assembly entry point."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from common.contracts import (
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    ImageInput,
    QualityLevel,
    QualityResult,
    SceneLabel,
    SceneResult,
    SensorType,
    Split,
    StrategyResult,
)
from common.errors import ConfigError


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_formal_registry(
    tmp_path: Path,
    *,
    include_onnx_scene_and_decision: bool = False,
    include_onnx_detectors: bool = False,
) -> tuple[Path, Path]:
    artifact_root = tmp_path / "artifacts_root"
    models: list[dict[str, object]] = []
    for model_id, module, relative_path in (
        ("scene_v1", "scene", "artifacts/models/scene/scene_v1/model.pth"),
        ("decision_v1", "decision", "artifacts/models/decision/decision_v1/model.pth"),
        ("det_ir_v1", "detection", "artifacts/models/detection/det_ir_v1/model.pt"),
        ("det_sar_v1", "detection", "artifacts/models/detection/det_sar_v1/model.pt"),
    ):
        path = artifact_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(model_id.encode("ascii"))
        entry: dict[str, object] = {
            "model_id": model_id,
            "version": "1.0.0",
            "owner": "student_3" if module in {"scene", "decision"} else "student_4",
            "module": module,
            "backend": "pytorch",
            "artifact_path": relative_path,
            "dataset_version": "base_split_v1",
            "reproduce_command": "python -m module.command",
            "sha256": _sha256(path),
        }
        if module == "scene":
            entry["input_size"] = [224, 224]
        if module == "detection":
            entry["input_size"] = [640, 640]
        models.append(entry)
    if include_onnx_scene_and_decision:
        for model_id, module, relative_path in (
            ("scene_v1_onnx", "scene", "artifacts/models/scene/scene_v1/scene_v1.onnx"),
            ("decision_v1_onnx", "decision", "artifacts/models/decision/decision_v1/decision_v1.onnx"),
        ):
            path = artifact_root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(model_id.encode("ascii"))
            models.append(
                {
                    "model_id": model_id,
                    "version": "1.0.0",
                    "owner": "student_3",
                    "module": module,
                    "backend": "onnxruntime_cpu",
                    "artifact_path": relative_path,
                    "dataset_version": "base_split_v1",
                    "reproduce_command": "python -m module.export_onnx",
                    "sha256": _sha256(path),
                    "input_size": [224, 224] if module == "scene" else None,
                }
            )
    if include_onnx_detectors:
        for model_id, relative_path in (
            ("det_ir_v1_onnx", "artifacts/models/detection/det_ir_v1/model.onnx"),
            ("det_sar_v1_onnx", "artifacts/models/detection/det_sar_v1/model.onnx"),
        ):
            path = artifact_root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(model_id.encode("ascii"))
            models.append(
                {
                    "model_id": model_id,
                    "version": "1.0.0",
                    "owner": "student_6",
                    "module": "detection",
                    "backend": "onnxruntime_cpu",
                    "artifact_path": relative_path,
                    "dataset_version": "base_split_v1",
                    "reproduce_command": "python -m detection.export_onnx",
                    "sha256": _sha256(path),
                    "input_size": [640, 640],
                }
            )
    registry_path = tmp_path / "model_registry.yaml"
    registry_path.write_text(
        yaml.safe_dump({"registry_version": "1.0", "models": models}, sort_keys=False),
        encoding="utf-8",
    )
    return registry_path, artifact_root


def _item() -> ImageInput:
    return ImageInput(
        meta=FrameMeta(
            frame_id="ir_sea_000001",
            image_path=Path("C:/samples/ir_sea_000001.png"),
            label_path=None,
            sensor_type=SensorType.IR,
            scene_label=SceneLabel.UNKNOWN,
            split=Split.TEST,
            width=640,
            height=512,
            sha256=None,
            process_version="raw",
        ),
        image=np.zeros((512, 640), dtype=np.uint8),
    )


class _SceneDouble:
    def __init__(self, model_version: str) -> None:
        self.model_version = model_version

    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        return SceneResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            scene_label=SceneLabel.SEA,
            sensor_type=item.meta.sensor_type,
            scene_confidence=0.8,
            model_version=self.model_version,
        )


class _DecisionDouble:
    def __init__(self, model_version: str) -> None:
        self.model_version = model_version

    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id="det_ir",
            preprocess_ops=("raw",),
            input_size=(640, 512),
            conf_threshold=0.25,
            nms_threshold=0.45,
            fusion_mode="none",
            fallback_used=False,
            strategy_version=self.model_version,
        )


class _DetectorDouble:
    def __init__(self, detector_id: str, model_version: str) -> None:
        self.detector_id = detector_id
        self.model_version = model_version

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        return DetectionResult(
            frame_id=item.meta.frame_id,
            trace_id=request.trace_id,
            boxes=(),
            scores=(),
            labels=(),
            coordinate_format="xyxy_pixels",
            model_version=self.model_version,
            inference_time_ms=0.1,
        )


def test_formal_pipeline_verifies_artifacts_and_runs_injected_real_role_boundaries(
    tmp_path: Path,
) -> None:
    from pipeline.formal import build_formal_pipeline

    registry_path, artifact_root = _write_formal_registry(tmp_path)
    seen: dict[str, object] = {}

    def scene_factory(weights: Path, *, device: str, model_version: str) -> _SceneDouble:
        seen["scene"] = (weights, device, model_version)
        return _SceneDouble(model_version)

    def decision_factory(weights: Path, *, device: str, model_version: str) -> _DecisionDouble:
        seen["decision"] = (weights, device, model_version)
        return _DecisionDouble(model_version)

    def detector_factory(
        weights: Path,
        *,
        detector_id: str,
        model_version: str,
        device: str,
        model_input_size: int,
    ) -> _DetectorDouble:
        seen[detector_id] = (weights, model_version, device, model_input_size)
        return _DetectorDouble(detector_id, model_version)

    pipeline = build_formal_pipeline(
        registry_path=registry_path,
        artifact_root=artifact_root,
        device="cpu",
        scene_analyzer_factory=scene_factory,
        decision_engine_factory=decision_factory,
        detector_factory=detector_factory,
    )
    result = pipeline.run(_item(), trace_id="formal-trace")

    assert result.scene.model_version == "scene_v1@1.0.0"
    assert result.strategy.strategy_version == "decision_v1@1.0.0"
    assert result.requested_detector_id == "det_ir"
    assert result.resolved_detector_id == "det_ir"
    assert result.detections.model_version == "det_ir_v1@1.0.0"
    assert result.fallback_used is False
    assert seen["scene"][2] == "scene_v1@1.0.0"
    assert seen["decision"][2] == "decision_v1@1.0.0"
    assert seen["det_ir"][1:] == ("det_ir_v1@1.0.0", "cpu", 640)
    assert seen["det_sar"][1:] == ("det_sar_v1@1.0.0", "cpu", 640)


def test_formal_pipeline_rejects_sha_mismatch_before_model_factories_run(tmp_path: Path) -> None:
    from pipeline.formal import build_formal_pipeline

    registry_path, artifact_root = _write_formal_registry(tmp_path)
    tampered = artifact_root / "artifacts/models/detection/det_ir_v1/model.pt"
    tampered.write_bytes(b"tampered")

    def fail_scene(*args, **kwargs):
        pytest.fail("model factories must not run after artifact integrity failure")

    with pytest.raises(ConfigError, match="sha256 mismatch for formal model det_ir_v1"):
        build_formal_pipeline(
            registry_path=registry_path,
            artifact_root=artifact_root,
            scene_analyzer_factory=fail_scene,
            decision_engine_factory=fail_scene,
            detector_factory=fail_scene,
        )


def test_formal_pipeline_can_run_an_explicit_onnx_pytorch_hybrid(tmp_path: Path) -> None:
    """Scene/decision may use ONNX while detectors remain on the validated PT backend."""
    from pipeline.formal import build_formal_pipeline

    registry_path, artifact_root = _write_formal_registry(
        tmp_path,
        include_onnx_scene_and_decision=True,
    )
    seen: dict[str, object] = {}

    def scene_onnx_factory(weights: Path, *, model_version: str) -> _SceneDouble:
        seen["scene_onnx"] = (weights, model_version)
        return _SceneDouble(model_version)

    def decision_onnx_factory(weights: Path, *, model_version: str) -> _DecisionDouble:
        seen["decision_onnx"] = (weights, model_version)
        return _DecisionDouble(model_version)

    def detector_factory(
        weights: Path,
        *,
        detector_id: str,
        model_version: str,
        device: str,
        model_input_size: int,
    ) -> _DetectorDouble:
        return _DetectorDouble(detector_id, model_version)

    pipeline = build_formal_pipeline(
        registry_path=registry_path,
        artifact_root=artifact_root,
        runtime="hybrid_onnx",
        scene_onnx_analyzer_factory=scene_onnx_factory,
        decision_onnx_engine_factory=decision_onnx_factory,
        detector_factory=detector_factory,
    )
    result = pipeline.run(_item(), trace_id="hybrid-trace")

    assert result.timing.backend == "cpu_hybrid_onnx_pytorch"
    assert result.scene.model_version == "scene_v1@1.0.0"
    assert result.strategy.strategy_version == "decision_v1@1.0.0"
    assert seen["scene_onnx"][1] == "scene_v1@1.0.0"
    assert seen["decision_onnx"][1] == "decision_v1@1.0.0"


def test_formal_pipeline_can_run_all_formal_models_on_onnx_runtime(tmp_path: Path) -> None:
    from pipeline.formal import build_formal_pipeline

    registry_path, artifact_root = _write_formal_registry(
        tmp_path,
        include_onnx_scene_and_decision=True,
        include_onnx_detectors=True,
    )
    seen: dict[str, object] = {}

    def scene_onnx_factory(weights: Path, *, model_version: str) -> _SceneDouble:
        return _SceneDouble(model_version)

    def decision_onnx_factory(weights: Path, *, model_version: str) -> _DecisionDouble:
        return _DecisionDouble(model_version)

    def detector_onnx_factory(
        weights: Path,
        *,
        detector_id: str,
        model_version: str,
        model_input_size: int,
        class_count: int,
    ) -> _DetectorDouble:
        seen[detector_id] = (weights, model_version, model_input_size, class_count)
        return _DetectorDouble(detector_id, model_version)

    pipeline = build_formal_pipeline(
        registry_path=registry_path,
        artifact_root=artifact_root,
        runtime="onnx",
        scene_onnx_analyzer_factory=scene_onnx_factory,
        decision_onnx_engine_factory=decision_onnx_factory,
        onnx_detector_factory=detector_onnx_factory,
    )
    result = pipeline.run(_item(), trace_id="onnx-trace")

    assert result.timing.backend == "cpu_onnxruntime"
    assert result.detections.model_version == "det_ir_v1@1.0.0"
    assert seen["det_ir"][1:] == ("det_ir_v1@1.0.0", 640, 4)
    assert seen["det_sar"][1:] == ("det_sar_v1@1.0.0", 640, 4)
