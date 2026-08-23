from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common.contracts import DetectionRequest, FrameMeta, ImageInput, SceneLabel, SensorType, Split
from common.errors import ConfigError
from detection.yolo_backend import YoloDetector


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        boxes = SimpleNamespace(
            xyxy=FakeTensor([[1, 2, 30, 40], [50, 60, 90, 100]]),
            conf=FakeTensor([0.9, 0.8]),
            cls=FakeTensor([1, 3]),
        )
        return [SimpleNamespace(boxes=boxes)]


def make_item(tmp_path: Path) -> ImageInput:
    return ImageInput(
        FrameMeta(
            "sample",
            tmp_path / "sample.png",
            None,
            SensorType.IR,
            SceneLabel.AIR,
            Split.TEST,
            640,
            512,
            None,
            "raw",
        ),
        np.zeros((512, 640), dtype=np.uint8),
    )


def make_request() -> DetectionRequest:
    return DetectionRequest("sample", "trace-yolo", (640, 512), 0.25, 0.45)


def test_yolo_backend_converts_multiple_detections(tmp_path: Path):
    model = FakeModel()
    detector = YoloDetector(
        tmp_path / "best.pt",
        model_version="det-ir-test-v1",
        detector_id="det_ir",
        device="cpu",
        model=model,
    )

    result = detector.detect(make_item(tmp_path), make_request())

    assert result.boxes == ((1.0, 2.0, 30.0, 40.0), (50.0, 60.0, 90.0, 100.0))
    assert result.labels == (1, 3)
    assert result.scores == pytest.approx((0.9, 0.8))
    assert result.frame_id == "sample"
    assert result.trace_id == "trace-yolo"
    assert result.model_version == "det-ir-test-v1"
    assert detector.detector_id == "det_ir"
    assert model.calls[0]["imgsz"] == 640
    assert model.calls[0]["rect"] is False
    assert model.calls[0]["device"] == "cpu"
    assert model.calls[0]["source"].shape == (512, 640, 3)


def test_yolo_backend_emits_explicit_model_version_not_weights_stem(tmp_path: Path):
    detector = YoloDetector(
        tmp_path / "det_ir_v1" / "model.pt",
        model_version="det-ir-v1.2.0",
        model=FakeModel(),
    )

    result = detector.detect(make_item(tmp_path), make_request())

    assert result.model_version == "det-ir-v1.2.0"
    assert result.model_version != detector.weights.stem


def test_yolo_backend_strips_model_version(tmp_path: Path):
    detector = YoloDetector(
        tmp_path / "best.pt",
        model_version="  det-ir-v1.2.0  ",
        model=FakeModel(),
    )

    assert detector.model_version == "det-ir-v1.2.0"


@pytest.mark.parametrize("model_version", ["", "   ", None, 1])
def test_yolo_backend_rejects_invalid_model_version(
    tmp_path: Path, model_version: object
):
    with pytest.raises(ConfigError, match="model_version"):
        YoloDetector(
            tmp_path / "best.pt",
            model_version=model_version,
            model=FakeModel(),
        )


def test_yolo_backend_requires_explicit_model_version(tmp_path: Path):
    with pytest.raises(TypeError, match="model_version"):
        YoloDetector(tmp_path / "best.pt", model=FakeModel())
