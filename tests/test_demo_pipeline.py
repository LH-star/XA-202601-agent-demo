from pathlib import Path

import numpy as np
from PIL import Image

from common.contracts import DetectionResult
from decision.rule_based import RuleBasedPlanner
from incremental.buffer import IncrementalBuffer
from pipeline.controller import AgentPipeline
from pipeline.controller import build_demo_pipeline
from scene_understanding.baseline import BaselineSceneAnalyzer


def test_demo_pipeline_runs_complete_chain(tmp_path: Path):
    image_path = tmp_path / "ir_r1_base_air_000001.png"
    image = np.zeros((512, 640), dtype=np.uint8)
    image[180:280, 250:370] = 255
    Image.fromarray(image).save(image_path)

    result = build_demo_pipeline(class_count=4).run(image_path)

    assert result.scene.scene_type == "air"
    assert result.scene.sensor_type == "ir"
    assert result.strategy.detector_name == "baseline"
    assert result.detections.boxes.shape[1] == 4
    assert result.total_time > 0
    assert result.end_to_end_fps > 0
    assert result.trace_id


def test_pipeline_applies_strategy_confidence_threshold(tmp_path: Path):
    class LowScoreDetector:
        def detect(self, item, strategy):
            return DetectionResult(
                boxes=np.array([[1, 1, 20, 20]], dtype=np.float32),
                scores=np.array([0.1], dtype=np.float32),
                labels=np.array([0], dtype=np.int64),
                inference_time=0.001,
                model_version="test-low-score",
            )

    image_path = tmp_path / "ir_r1_base_air_000002.png"
    Image.fromarray(np.zeros((512, 640), dtype=np.uint8)).save(image_path)
    pipeline = AgentPipeline(
        BaselineSceneAnalyzer(), RuleBasedPlanner(), LowScoreDetector(), IncrementalBuffer()
    )

    result = pipeline.run(image_path)

    assert len(result.detections.scores) == 0
