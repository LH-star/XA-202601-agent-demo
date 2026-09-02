from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from common.contracts import DetectionRequest, FrameMeta, ImageInput, SceneLabel, SensorType, Split
from common.errors import RecoverableModelError


class RecordingOnnxBackend:
    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self.inputs: list[np.ndarray] = []

    def run(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
        self.inputs.append(np.asarray(value))
        return (self.output,)


def make_item(tmp_path: Path) -> ImageInput:
    return ImageInput(
        FrameMeta(
            "sample",
            tmp_path / "sample.png",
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


def make_request() -> DetectionRequest:
    return DetectionRequest("sample", "trace-onnx", (640, 512), 0.25, 0.45)


def raw_predictions() -> np.ndarray:
    """Three YOLOv8 candidates: one duplicate and two final boxes."""
    output = np.zeros((1, 8, 3), dtype=np.float32)
    # xywh in the fixed 640x640 letterboxed image.
    output[0, :4, 0] = (320.0, 320.0, 128.0, 128.0)
    output[0, :4, 1] = (322.0, 320.0, 128.0, 128.0)
    output[0, :4, 2] = (120.0, 164.0, 80.0, 80.0)
    # Channels 4..7 are class confidences for the four frozen classes.
    output[0, 5, 0] = 0.90
    output[0, 5, 1] = 0.85
    output[0, 6, 2] = 0.75
    return output


def test_onnx_yolo_detector_decodes_nms_and_restores_original_coordinates(tmp_path: Path) -> None:
    from detection.onnx_backend import OnnxYoloDetector

    backend = RecordingOnnxBackend(raw_predictions())
    detector = OnnxYoloDetector(
        tmp_path / "model.onnx",
        model_version="det-ir-v1.0.0",
        detector_id="det_ir",
        model_input_size=640,
        class_count=4,
        backend=backend,
    )

    result = detector.detect(make_item(tmp_path), make_request())

    assert backend.inputs[0].shape == (1, 3, 640, 640)
    np.testing.assert_allclose(
        np.asarray(result.boxes),
        np.asarray(((256.0, 192.0, 384.0, 320.0), (80.0, 60.0, 160.0, 140.0))),
    )
    assert result.scores == pytest.approx((0.90, 0.75))
    assert result.labels == (1, 2)
    assert result.coordinate_format == "xyxy_pixels"
    assert result.model_version == "det-ir-v1.0.0"


def test_onnx_yolo_detector_rejects_unexpected_output_channel_count(tmp_path: Path) -> None:
    from detection.onnx_backend import OnnxYoloDetector

    detector = OnnxYoloDetector(
        tmp_path / "model.onnx",
        model_version="det-ir-v1.0.0",
        class_count=4,
        backend=RecordingOnnxBackend(np.zeros((1, 7, 2), dtype=np.float32)),
    )

    with pytest.raises(RecoverableModelError, match="unexpected output shape"):
        detector.detect(make_item(tmp_path), make_request())


def test_onnx_yolo_decoder_import_does_not_require_onnxruntime() -> None:
    script = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.startswith('onnxruntime'):
        raise ImportError('onnxruntime intentionally unavailable')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from detection.onnx_backend import OnnxYoloDetector
assert OnnxYoloDetector.__name__ == 'OnnxYoloDetector'
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
