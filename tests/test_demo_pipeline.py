from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.controller import build_v1_demo_pipeline, load_v1_image_input


def test_demo_pipeline_runs_complete_chain(tmp_path: Path):
    image_path = tmp_path / "ir_r1_base_air_000001.png"
    image = np.zeros((512, 640), dtype=np.uint8)
    image[180:280, 250:370] = 255
    Image.fromarray(image).save(image_path)

    item = load_v1_image_input(image_path)
    result = build_v1_demo_pipeline(class_count=4).run(item, trace_id="demo-trace")

    assert result.scene.scene_label.value == "air"
    assert result.scene.sensor_type.value == "IR"
    assert result.strategy.detector_id == "det_ir"
    assert result.detections.coordinate_format == "xyxy_pixels"
    assert result.timing.total_time_ms > 0
    assert result.trace_id == "demo-trace"


def test_demo_pipeline_keeps_empty_detection_result_valid(tmp_path: Path):
    image_path = tmp_path / "ir_r1_base_air_000002.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    item = load_v1_image_input(image_path)
    result = build_v1_demo_pipeline(class_count=4).run(item, trace_id="empty-detection")

    assert result.detections.boxes == ()
    assert result.detections.scores == ()
    assert result.detections.labels == ()
