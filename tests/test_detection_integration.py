"""
Integration tests for detection injection into Pipeline.
"""
import pytest
from pathlib import Path

from detection.yolo_backend import YoloDetector


@pytest.fixture
def ir_detector():
    model_path = Path("runs/detect/det_ir_v1/weights/best.pt")
    if not model_path.exists():
        pytest.skip(f"Model not found at {model_path}")
    return YoloDetector(
        weights=model_path,
        model_version="v1.0",
        detector_id="det_ir",
        device="cpu"
    )


def test_detector_registration(ir_detector):
    """
    Verify that det_ir can be injected into the detectors dict,
    which mirrors how PipelineComponents will use it.
    """
    detectors = {
        "baseline": None,
        "det_ir": ir_detector,
        "det_sar": None,
    }

    requested_id = "det_ir"
    resolved = detectors.get(requested_id)

    assert resolved is not None
    assert resolved.detector_id == "det_ir"