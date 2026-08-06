"""
Tests for the detection model adapter using the actual trained weights.
"""
import pytest
from pathlib import Path
import numpy as np

from detection.yolo_backend import YoloDetector
from common.contracts import ImageInput, DetectionRequest, FrameMeta, SensorType, SceneLabel, Split


@pytest.fixture(scope="module")
def ir_detector():
    """Load the actual trained IR detector weights."""
    model_path = Path("runs/detect/det_ir_v1/weights/best.pt")
    if not model_path.exists():
        pytest.skip(f"IR model not found at {model_path}. Please run training first.")
    return YoloDetector(
        weights=model_path,
        model_version="v1.0",
        detector_id="det_ir",
        device="cpu"
    )


def test_detector_id(ir_detector):
    """Verify the detector returns the correct stable routing ID."""
    assert ir_detector.detector_id == "det_ir"


def test_empty_detection(ir_detector):
    """Test that a black image returns an empty result with correct format."""
    fake_image = np.zeros((640, 640, 3), dtype=np.uint8)

    meta = FrameMeta(
        frame_id="test_empty",
        image_path=Path("fake"),
        label_path=Path(""),
        sensor_type=SensorType.IR,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=640,
        height=640,
        sha256=None,
        process_version="v1"
    )
    item = ImageInput(image=fake_image, meta=meta)

    request = DetectionRequest(
        frame_id="test_empty",
        trace_id="test_trace",
        conf_threshold=0.25,
        nms_threshold=0.45,
        input_size=(640, 640)
    )

    result = ir_detector.detect(item, request)

    assert len(result.boxes) == 0
    assert len(result.scores) == 0
    assert len(result.labels) == 0
    assert result.coordinate_format == "xyxy_pixels"
    assert result.model_version == "v1.0"


def test_detection_runs(ir_detector):
    """Test that the detector runs on a random image without crashing."""
    fake_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    meta = FrameMeta(
        frame_id="test_random",
        image_path=Path("fake"),
        label_path=Path(""),
        sensor_type=SensorType.IR,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=640,
        height=640,
        sha256=None,
        process_version="v1"
    )
    item = ImageInput(image=fake_image, meta=meta)

    request = DetectionRequest(
        frame_id="test_random",
        trace_id="test_trace",
        conf_threshold=0.25,
        nms_threshold=0.45,
        input_size=(640, 640)
    )

    result = ir_detector.detect(item, request)
    assert isinstance(result.boxes, tuple)
    assert isinstance(result.scores, tuple)
    assert isinstance(result.labels, tuple)
    assert len(result.boxes) == len(result.scores) == len(result.labels)

def test_class_id_range(ir_detector):
    """Verify predicted class IDs are within the valid range (0-3)."""
    fake_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    meta = FrameMeta(
        frame_id="test_class",
        image_path=Path("fake"),
        label_path=Path(""),
        sensor_type=SensorType.IR,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=640,
        height=640,
        sha256=None,
        process_version="v1"
    )
    item = ImageInput(image=fake_image, meta=meta)
    request = DetectionRequest(
        frame_id="test_class",
        trace_id="test_trace",
        conf_threshold=0.25,
        nms_threshold=0.45,
        input_size=(640, 640)
    )
    result = ir_detector.detect(item, request)
    for label in result.labels:
        assert 0 <= label < 4, f"Invalid class ID {label}"


def test_invalid_weight_path():
    """Test that YoloDetector raises BackendUnavailable for missing weights."""
    from common.errors import BackendUnavailable
    with pytest.raises(BackendUnavailable):
        YoloDetector(
            weights=Path("non_existent.pt"),
            model_version="v1.0",
            detector_id="det_ir"
        )

import json
import pytest
from common.errors import BackendUnavailable


def test_detection_result_json_serializable(ir_detector):
    """验证 DetectionResult 可 JSON 序列化，不包含 NaN/Infinity。"""
    fake_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    meta = FrameMeta(
        frame_id="test_json",
        image_path=Path("fake"),
        label_path=Path(""),
        sensor_type=SensorType.IR,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=640,
        height=640,
        sha256=None,
        process_version="v1"
    )
    item = ImageInput(image=fake_image, meta=meta)
    request = DetectionRequest(
        frame_id="test_json",
        trace_id="test_trace",
        conf_threshold=0.25,
        nms_threshold=0.45,
        input_size=(640, 640)
    )
    result = ir_detector.detect(item, request)
    
    # 序列化为 JSON
    json_str = json.dumps({
        "boxes": result.boxes,
        "scores": result.scores,
        "labels": result.labels,
        "coordinate_format": result.coordinate_format,
        "model_version": result.model_version,
        "inference_time_ms": result.inference_time_ms,
    }, allow_nan=False)
    
    data = json.loads(json_str)
    assert data["coordinate_format"] == "xyxy_pixels"
    assert data["model_version"] == "v1.0"
    assert isinstance(data["boxes"], list)


def test_detection_with_input_size_640x512(ir_detector):
    """验证模型接受 input_size=(640, 512) 并正确输出。"""
    fake_image = np.random.randint(0, 255, (512, 640, 3), dtype=np.uint8)
    meta = FrameMeta(
        frame_id="test_640x512",
        image_path=Path("fake"),
        label_path=Path(""),
        sensor_type=SensorType.IR,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=640,
        height=512,
        sha256=None,
        process_version="v1"
    )
    item = ImageInput(image=fake_image, meta=meta)
    request = DetectionRequest(
        frame_id="test_640x512",
        trace_id="test_trace",
        conf_threshold=0.25,
        nms_threshold=0.45,
        input_size=(640, 512)
    )
    result = ir_detector.detect(item, request)
    
    assert result.coordinate_format == "xyxy_pixels"
    for box in result.boxes:
        x1, y1, x2, y2 = box
        assert 0 <= x1 <= x2 <= 640
        assert 0 <= y1 <= y2 <= 512


def test_invalid_weight_raises_backend_unavailable():
    """验证无效权重路径抛出 BackendUnavailable。"""
    with pytest.raises(BackendUnavailable):
        YoloDetector(
            weights=Path("non_existent.pt"),
            model_version="v1.0",
            detector_id="det_ir"
        )