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
