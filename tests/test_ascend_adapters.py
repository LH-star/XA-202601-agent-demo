from __future__ import annotations

from pathlib import Path

import numpy as np

from common.contracts import (
    DetectionRequest,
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


def _item(tmp_path: Path) -> ImageInput:
    return ImageInput(
        FrameMeta(
            "frame",
            tmp_path / "frame.png",
            None,
            SensorType.IR,
            SceneLabel.UNKNOWN,
            Split.TEST,
            640,
            512,
            None,
            "raw",
        ),
        np.zeros((512, 640), dtype=np.uint8),
    )


def _request() -> DetectionRequest:
    return DetectionRequest("frame", "ascend-trace", (640, 512), 0.25, 0.45)


def _raw_predictions() -> np.ndarray:
    output = np.zeros((1, 8, 2), dtype=np.float32)
    output[0, :4, 0] = (320.0, 320.0, 128.0, 128.0)
    output[0, :4, 1] = (120.0, 164.0, 80.0, 80.0)
    output[0, 5, 0] = 0.90
    output[0, 6, 1] = 0.75
    return output


def test_ascend_yolo_detector_reuses_frozen_decoder_and_closes_session(tmp_path: Path) -> None:
    from deployment.ascend.detector_adapter import AscendYoloDetector

    om_path = tmp_path / "det_ir.om"
    om_path.write_bytes(b"om")

    class FakeSession:
        closed = False

        def __init__(self, path: Path, *, device_id: int) -> None:
            assert path == om_path
            assert device_id == 0

        def run(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
            assert value.shape == (1, 3, 640, 640)
            return (_raw_predictions(),)

        def close(self) -> None:
            type(self).closed = True

    detector = AscendYoloDetector(
        om_path,
        model_version="det_ir_v1@1.0.0",
        detector_id="det_ir",
        session_factory=FakeSession,
    )

    result = detector.detect(_item(tmp_path), _request())
    detector.close()

    np.testing.assert_allclose(
        np.asarray(result.boxes),
        np.asarray(((256.0, 192.0, 384.0, 320.0), (80.0, 60.0, 160.0, 140.0))),
    )
    assert result.labels == (1, 2)
    assert FakeSession.closed is True


def test_ascend_yolo_detector_closes_session_when_decoder_setup_fails(tmp_path: Path) -> None:
    from common.errors import BackendUnavailable
    from deployment.ascend.detector_adapter import AscendYoloDetector

    om_path = tmp_path / "det_ir.om"
    om_path.write_bytes(b"om")

    class FakeSession:
        closed = False

        def __init__(self, _path: Path, *, device_id: int) -> None:
            pass

        def close(self) -> None:
            type(self).closed = True

    try:
        AscendYoloDetector(
            om_path,
            model_version="det_ir_v1@1.0.0",
            detector_id="det_ir",
            class_count=0,
            session_factory=FakeSession,
        )
    except BackendUnavailable:
        pass
    else:
        raise AssertionError("invalid decoder configuration must reject the adapter")

    assert FakeSession.closed is True


def test_ascend_scene_and_decision_adapters_reuse_acl_sessions_and_contract_features(tmp_path: Path) -> None:
    from deployment.ascend.decision_adapter import AscendDecisionEngine
    from deployment.ascend.scene_adapter import AscendSceneAnalyzer

    scene_model = tmp_path / "scene.om"
    decision_model = tmp_path / "decision.om"
    scene_model.write_bytes(b"scene")
    decision_model.write_bytes(b"decision")

    class SceneSession:
        closed = False

        def __init__(self, path: Path, *, device_id: int) -> None:
            assert path == scene_model
            assert device_id == 0

        def run(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
            assert value.shape == (1, 1, 224, 224)
            return (np.asarray([[0.0, 2.0, 0.0, 0.0]], dtype=np.float32),)

        def close(self) -> None:
            type(self).closed = True

    class DecisionSession:
        closed = False

        def __init__(self, path: Path, *, device_id: int) -> None:
            assert path == decision_model
            assert device_id == 0

        def run(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
            assert value.shape == (1, 11)
            return (np.asarray([[0.0, 1.0]], dtype=np.float32),)

        def close(self) -> None:
            type(self).closed = True

    scene_analyzer = AscendSceneAnalyzer(scene_model, model_version="scene_v1@1.0.0", session_factory=SceneSession)
    decision_engine = AscendDecisionEngine(
        decision_model, model_version="decision_v1@1.0.0", session_factory=DecisionSession
    )
    scene = scene_analyzer.analyze(_item(tmp_path), "ascend-trace")
    quality = QualityResult(
        frame_id="frame",
        trace_id="ascend-trace",
        blur_score=0.8,
        contrast_score=0.3,
        noise_score=0.1,
        brightness_score=0.5,
        quality_level=QualityLevel.HIGH,
        model_version="quality_baseline_v1",
    )
    strategy = decision_engine.plan(scene, quality)
    scene_analyzer.close()
    decision_engine.close()

    assert scene.scene_label is SceneLabel.SEA
    assert scene.model_version == "scene_v1@1.0.0"
    assert strategy.detector_id == "det_sar"
    assert strategy.strategy_version == "decision_v1@1.0.0"
    assert SceneSession.closed is True
    assert DecisionSession.closed is True
