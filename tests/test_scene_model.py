import numpy as np
from pathlib import Path
from PIL import Image
from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, Split
from scene_understanding.adapter import PixelSceneAnalyzer


def test_adapter_does_not_depend_on_filename():
    """防泄漏测试：修改文件名和 metadata，模型预测必须不变"""
    # 1. 创建一张固定的测试图像
    img_array = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

    # 2. 构造两个不同的文件名/元数据，但图像内容相同
    meta1 = FrameMeta(
        frame_id="test1",
        image_path=Path("/fake/urban_image.png"),
        label_path=None,
        sensor_type=SensorType.UNKNOWN,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=100,
        height=100,
        sha256=None,
        process_version="raw",
    )
    meta2 = FrameMeta(
        frame_id="test2",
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

    item1 = ImageInput(meta=meta1, image=img_array)
    item2 = ImageInput(meta=meta2, image=img_array)

    # 3. 加载模型并预测
    analyzer = PixelSceneAnalyzer("artifacts/models/scene/scene_v1/model.pth")

    result1 = analyzer.analyze(item1, "trace-1")
    result2 = analyzer.analyze(item2, "trace-2")

    # 4. 断言：图像相同，预测相同（不依赖文件名）
    assert result1.scene_label == result2.scene_label, \
        f"文件名影响预测: {result1.scene_label} vs {result2.scene_label}"
    assert result1.scene_confidence == result2.scene_confidence, \
        "置信度因文件名变化"

    print("防泄漏测试通过！模型预测不依赖文件名和 metadata。")