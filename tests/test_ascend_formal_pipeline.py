from __future__ import annotations

from pathlib import Path

import numpy as np

from common.contracts import (
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    ImageInput,
    QualityResult,
    SceneLabel,
    SceneResult,
    SensorResolutionResult,
    SensorType,
    Split,
    StrategyResult,
)


def _item(tmp_path: Path) -> ImageInput:
    return ImageInput(
        FrameMeta(
            "frame",
            tmp_path / "frame.png",
            None,
            SensorType.SAR,
            SceneLabel.UNKNOWN,
            Split.TEST,
            640,
            512,
            None,
            "raw",
        ),
        np.zeros((512, 640), dtype=np.uint8),
    )


class _SceneDouble:
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        return SceneResult(item.meta.frame_id, trace_id, SceneLabel.FOREST, item.meta.sensor_type, 0.9, "scene_v1@1.0.0")


class _DecisionDouble:
    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        return StrategyResult(
            scene.frame_id,
            scene.trace_id,
            "det_sar",
            ("raw",),
            (640, 512),
            0.25,
            0.45,
            "none",
            False,
            "decision_v1@1.0.0",
        )


class _DetectorDouble:
    def __init__(self, detector_id: str, model_version: str) -> None:
        self.detector_id = detector_id
        self.model_version = model_version

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        return DetectionResult(
            item.meta.frame_id,
            request.trace_id,
            (),
            (),
            (),
            "xyxy_pixels",
            self.model_version,
            0.1,
        )


def test_ascend_formal_pipeline_lazily_loads_only_the_routed_detector(tmp_path: Path) -> None:
    from pipeline.ascend_formal import build_ascend_pipeline

    paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det_ir", "det_sar")}
    for path in paths.values():
        path.write_bytes(path.stem.encode("ascii"))
    loaded: list[Path] = []

    def detector_factory(
        path: Path,
        *,
        detector_id: str,
        model_version: str,
        **_kwargs: object,
    ) -> _DetectorDouble:
        loaded.append(path)
        return _DetectorDouble(detector_id, model_version)

    class RuntimeDouble:
        closed = False

        def close(self) -> None:
            type(self).closed = True

    pipeline = build_ascend_pipeline(
        scene_model=paths["scene"],
        decision_model=paths["decision"],
        det_ir_model=paths["det_ir"],
        det_sar_model=paths["det_sar"],
        scene_factory=lambda *_args, **_kwargs: _SceneDouble(),
        decision_factory=lambda *_args, **_kwargs: _DecisionDouble(),
        detector_factory=detector_factory,
        runtime_factory=lambda **_kwargs: RuntimeDouble(),
    )
    result = pipeline.run(_item(tmp_path), trace_id="ascend-trace")

    assert result.requested_detector_id == "det_sar"
    assert result.resolved_detector_id == "det_sar"
    assert loaded == [paths["det_sar"]]
    pipeline.close()
    assert RuntimeDouble.closed is True


def test_ascend_formal_pipeline_fuses_explicit_old_detector_bindings(tmp_path: Path) -> None:
    from pipeline.ascend_formal import build_ascend_pipeline

    paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det_ir", "det_sar", "det_ir_old", "det_sar_old")}
    for path in paths.values():
        path.write_bytes(path.stem.encode("ascii"))
    loaded: list[tuple[Path, int, str]] = []

    class RuntimeDouble:
        def close(self) -> None:
            pass

    def detector_factory(path: Path, *, detector_id: str, model_version: str, class_count: int, **_kwargs: object) -> _DetectorDouble:
        loaded.append((path, class_count, detector_id))
        return _DetectorDouble(detector_id, model_version)

    pipeline = build_ascend_pipeline(
        scene_model=paths["scene"], decision_model=paths["decision"],
        det_ir_model=paths["det_ir"], det_sar_model=paths["det_sar"],
        det_ir_old_model=paths["det_ir_old"], det_sar_old_model=paths["det_sar_old"],
        class_count=6,
        scene_factory=lambda *_args, **_kwargs: _SceneDouble(),
        decision_factory=lambda *_args, **_kwargs: _DecisionDouble(),
        detector_factory=detector_factory,
        runtime_factory=lambda **_kwargs: RuntimeDouble(),
    )

    result = pipeline.run(_item(tmp_path), trace_id="fused-trace")

    assert result.resolved_detector_id == "det_sar"
    assert result.detections.model_version.startswith("class_partition_v1:")
    assert loaded == [(paths["det_sar_old"], 4, "det_sar_old"), (paths["det_sar"], 6, "det_sar")]
    pipeline.close()


def test_ascend_formal_pipeline_resolves_anonymous_sensor_before_routing(tmp_path: Path) -> None:
    from dataclasses import replace

    from pipeline.ascend_formal import build_ascend_pipeline

    paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det_ir", "det_sar", "sensor")}
    for path in paths.values():
        path.write_bytes(path.stem.encode("ascii"))

    class SensorDouble:
        def resolve(self, item: ImageInput, trace_id: str) -> SensorResolutionResult:
            return SensorResolutionResult(item.meta.frame_id, trace_id, SensorType.SAR, 0.9, "sensor_v1@1.0.0")

    class RuntimeDouble:
        def close(self) -> None:
            pass

    pipeline = build_ascend_pipeline(
        scene_model=paths["scene"],
        decision_model=paths["decision"],
        det_ir_model=paths["det_ir"],
        det_sar_model=paths["det_sar"],
        sensor_model=paths["sensor"],
        scene_factory=lambda *_args, **_kwargs: _SceneDouble(),
        decision_factory=lambda *_args, **_kwargs: _DecisionDouble(),
        sensor_factory=lambda *_args, **_kwargs: SensorDouble(),
        detector_factory=lambda path, *, detector_id, model_version, **_kwargs: _DetectorDouble(detector_id, model_version),
        runtime_factory=lambda **_kwargs: RuntimeDouble(),
    )

    result = pipeline.run(
        ImageInput(replace(_item(tmp_path).meta, sensor_type=SensorType.UNKNOWN), _item(tmp_path).image),
        trace_id="ascend-auto-trace",
    )

    assert result.sensor_resolution is not None
    assert result.sensor_resolution.sensor_type is SensorType.SAR
    assert result.scene.sensor_type is SensorType.SAR
    assert "sensor_v1@1.0.0" in result.timing.model_versions
    pipeline.close()


def test_ascend_formal_pipeline_rejects_sensor_factory_without_sensor_model(tmp_path: Path) -> None:
    import pytest

    from common.errors import ConfigError
    from pipeline.ascend_formal import build_ascend_pipeline

    paths = {name: tmp_path / f"{name}.om" for name in ("scene", "decision", "det_ir", "det_sar")}
    for path in paths.values():
        path.write_bytes(path.stem.encode("ascii"))

    with pytest.raises(ConfigError, match="sensor_factory requires sensor_model"):
        build_ascend_pipeline(
            scene_model=paths["scene"],
            decision_model=paths["decision"],
            det_ir_model=paths["det_ir"],
            det_sar_model=paths["det_sar"],
            sensor_factory=lambda *_args, **_kwargs: object(),
        )
