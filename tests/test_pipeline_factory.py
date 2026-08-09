import pytest
import numpy as np
from pathlib import Path
from PIL import Image
from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, Split
from pipeline.factory import PipelineComponents, build_pipeline
from pipeline.preprocessing import IdentityPreprocessor
from decision.quality_baseline import BasicQualityEstimator
from decision.rule_based import RuleBasedPlanner
from detection.baseline import BaselineDetector
from incremental.buffer import IncrementalBuffer
from scene_understanding.adapter import PixelSceneAnalyzer


def test_pixel_scene_analyzer_injection():
    """验证 PixelSceneAnalyzer 能通过 PipelineComponents 正确注入并运行"""

    # 1. 创建分析器实例
    analyzer = PixelSceneAnalyzer("artifacts/models/scene/scene_v1/model.pth")

    # 2. 构造检测器（测试用）
    detectors = {
        "baseline": BaselineDetector(class_count=4, detector_id="baseline"),
    }

    # 3. 通过 PipelineComponents 注入
    components = PipelineComponents(
        preprocessor=IdentityPreprocessor(),
        scene_analyzer=analyzer,
        quality_estimator=BasicQualityEstimator(),
        decision_engine=RuleBasedPlanner(),
        detectors=detectors,
        incremental_selector=IncrementalBuffer(),
        default_detector_id="baseline",
    )

    pipeline = build_pipeline(components)

    # 4. 创建测试输入（随机像素，文件名故意不含场景词）
    img_array = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    meta = FrameMeta(
        frame_id="test_injection",
        image_path=Path("/fake/random_name.png"),
        label_path=None,
        sensor_type=SensorType.UNKNOWN,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=100,
        height=100,
        sha256=None,
        process_version="raw",
    )
    item = ImageInput(meta=meta, image=img_array)

    # 5. 运行 Pipeline
    result = pipeline.run(item, trace_id="injection_test")

    # 6. 断言：场景标签是有限值（不是 unknown），置信度在合理范围
    assert result.scene.scene_label in (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)
    assert 0.0 <= result.scene.scene_confidence <= 1.0
    print(f"注入测试通过！预测场景: {result.scene.scene_label}, 置信度: {result.scene.scene_confidence:.4f}")