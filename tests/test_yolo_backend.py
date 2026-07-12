from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common.contracts import DetectionRequest, FrameMeta, ImageInput, SceneLabel, SensorType, Split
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


def test_yolo_backend_converts_multiple_detections(tmp_path: Path):
    model = FakeModel()
    detector = YoloDetector(tmp_path / "best.pt", detector_id="det_ir", device="cpu", model=model)
    item = ImageInput(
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
    request = DetectionRequest("sample", "trace-yolo", (640, 512), 0.25, 0.45)

    result = detector.detect(item, request)

    assert result.boxes == ((1.0, 2.0, 30.0, 40.0), (50.0, 60.0, 90.0, 100.0))
    assert result.labels == (1, 3)
    assert result.scores == pytest.approx((0.9, 0.8))
    assert result.frame_id == "sample"
    assert result.trace_id == "trace-yolo"
    assert detector.detector_id == "det_ir"
    assert model.calls[0]["imgsz"] == (512, 640)
    assert model.calls[0]["device"] == "cpu"
