"""测试 BasicQualityEstimator 的行为：分数范围、边界情况、非有限值。"""

import numpy as np
import pytest
from common.errors import ContractError
from pathlib import Path
from common.contracts import ImageInput, FrameMeta, QualityLevel, SensorType, SceneLabel, Split
from decision.quality_baseline import BasicQualityEstimator


VALID_SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"


class TestBasicQualityEstimator:
    """直接测试 BasicQualityEstimator 的 assess 方法"""

    def test_normal_image_returns_valid_scores(self):
        """正常图像应返回 [0,1] 范围内的所有分数"""
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/test.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=100,
            height=100,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        item = ImageInput(image=image, meta=meta)
        result = BasicQualityEstimator().assess(item, "trace-123")

        assert 0.0 <= result.blur_score <= 1.0
        assert 0.0 <= result.contrast_score <= 1.0
        assert 0.0 <= result.noise_score <= 1.0
        assert 0.0 <= result.brightness_score <= 1.0
        assert result.quality_level in (QualityLevel.HIGH, QualityLevel.MEDIUM, QualityLevel.LOW)

    def test_empty_image_does_not_crash(self):
        """空图不应崩溃（注意：width/height 必须 >0）"""
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/empty.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=1,
            height=1,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        image = np.zeros((0, 0), dtype=np.uint8)
        item = ImageInput(image=image, meta=meta)
        result = BasicQualityEstimator().assess(item, "trace-123")

        assert isinstance(result.blur_score, float)
        assert isinstance(result.quality_level, QualityLevel)

    def test_single_pixel_image_does_not_crash(self):
        """单像素图像不应崩溃（边界情况）"""
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/single.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=1,
            height=1,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        image = np.zeros((1, 1), dtype=np.uint8)
        item = ImageInput(image=image, meta=meta)
        result = BasicQualityEstimator().assess(item, "trace-123")

        assert result.noise_score == 0.0
        assert isinstance(result.blur_score, float)

    def test_extreme_brightness_handled_safely(self):
        """极端亮度值应被安全裁剪到 [0,1] 范围内"""
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/extreme.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=100,
            height=100,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        image = np.full((100, 100), 255, dtype=np.uint8)
        item = ImageInput(image=image, meta=meta)
        result = BasicQualityEstimator().assess(item, "trace-123")

        assert 0.0 <= result.brightness_score <= 1.0
        assert 0.0 <= result.contrast_score <= 1.0

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_quality_rejects_non_finite_image(self, value):
        """质量评估遇到 NaN/Inf 时应抛出 ContractError"""
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/nonfinite.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=10,
            height=10,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        image = np.full((10, 10), value, dtype=np.float32)
        item = ImageInput(image=image, meta=meta)

        with pytest.raises(ContractError, match="must be finite"):
            BasicQualityEstimator().assess(item, "trace_non_finite")