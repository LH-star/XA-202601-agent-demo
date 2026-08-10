import numpy as np
from pathlib import Path
from dataclasses import replace
from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, Split
from scene_understanding.adapter import PixelSceneAnalyzer


def test_adapter_ignores_filename_and_metadata():
    """防泄漏测试：修改文件名、frame_id、scene_label 后预测结果不变"""
    # 1. 创建固定的测试像素
    pixels = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

    # 2. 创建基础 metadata
    base_meta = FrameMeta(
        frame_id="base",
        image_path=Path("/fake/image.png"),
        label_path=None,
        sensor_type=SensorType.UNKNOWN,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=100,
        height=100,
        sha256=None,
        process_version="raw",
    )

    # 3. 构造不同的 metadata（文件名、frame_id、scene_label 都不同）
    meta_a = replace(
        base_meta,
        frame_id="frame_a",
        image_path=Path("/fake/urban_image.png"),
        scene_label=SceneLabel.URBAN,
    )
    meta_b = replace(
        base_meta,
        frame_id="frame_b",
        image_path=Path("/fake/random_name.png"),
        scene_label=SceneLabel.FOREST,
    )

    item_a = ImageInput(meta=meta_a, image=pixels.copy())
    item_b = ImageInput(meta=meta_b, image=pixels.copy())

    # 4. 加载模型并预测
    analyzer = PixelSceneAnalyzer("artifacts/models/scene/scene_v1/model.pth")
    result_a = analyzer.analyze(item_a, "trace-1")
    result_b = analyzer.analyze(item_b, "trace-2")

    # 5. 断言：相同像素得到相同预测（不依赖文件名或 scene_label）
    assert result_a.scene_label == result_b.scene_label, \
        f"metadata 影响预测: {result_a.scene_label} vs {result_b.scene_label}"
    assert result_a.scene_confidence == result_b.scene_confidence, \
        "置信度因 metadata 变化"
    print(f"防泄漏测试通过！预测: {result_a.scene_label}, 置信度: {result_a.scene_confidence:.4f}")


def test_sensor_type_preserved_from_metadata():
    """验证 sensor_type 来自元数据，不从文件名猜测"""
    pixels = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

    # 文件名包含 IR，但元数据指定 UNKNOWN
    base_meta = FrameMeta(
        frame_id="test",
        image_path=Path("/fake/ir_image.png"),
        label_path=None,
        sensor_type=SensorType.UNKNOWN,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=100,
        height=100,
        sha256=None,
        process_version="raw",
    )

    item = ImageInput(meta=base_meta, image=pixels)
    analyzer = PixelSceneAnalyzer("artifacts/models/scene/scene_v1/model.pth")
    result = analyzer.analyze(item, "trace-sensor")

    # 即使文件名包含 ir，sensor_type 仍为 UNKNOWN
    assert result.sensor_type == SensorType.UNKNOWN, \
        f"sensor_type 不应从文件名猜测: {result.sensor_type}"
    print("sensor_type 来源测试通过！")