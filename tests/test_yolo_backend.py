from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common.contracts import ImageInput, StrategyResult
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
    detector = YoloDetector(tmp_path / "best.pt", device="cpu", model=model)
    item = ImageInput("sample", np.zeros((512, 640), dtype=np.uint8), tmp_path / "sample.png")
    strategy = StrategyResult("normalize", "yolo", (640, 512), 0.25, 0.45, 1.0)

    result = detector.detect(item, strategy)

    assert result.boxes.shape == (2, 4)
    assert result.labels.tolist() == [1, 3]
    assert result.scores.tolist() == pytest.approx([0.9, 0.8])
    assert model.calls[0]["imgsz"] == (512, 640)
    assert model.calls[0]["device"] == "cpu"
