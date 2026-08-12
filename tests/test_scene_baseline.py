"""测试 BaselineSceneAnalyzer 的行为：置信度逻辑、传感器影响、边界情况。"""

import numpy as np
import pytest
from pathlib import Path
from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, SceneResult, Split
from scene_understanding.baseline import BaselineSceneAnalyzer


# 有效的 64 位十六进制占位字符串
VALID_SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"


class TestBaselineSceneAnalyzer:
    """直接测试 BaselineSceneAnalyzer 的 analyze 方法"""

    def test_all_known_scenes_get_high_confidence(self):
        """air/sea/urban/forest 四种场景都应该得到 0.9 置信度，且无警告"""
        for scene_name in ("air", "sea", "urban", "forest"):
            meta = FrameMeta(
                frame_id="test",
                image_path=Path(f"/fake/{scene_name}_image.png"),
                label_path=Path("/fake/label.txt"),
                split=Split.TEST,
                width=100,
                height=100,
                sensor_type=SensorType.UNKNOWN,
                scene_label=SceneLabel.UNKNOWN,
                sha256=VALID_SHA256,
                process_version="v1",
            )
            item = ImageInput(image=np.zeros((100, 100)), meta=meta)
            result = BaselineSceneAnalyzer().analyze(item, "trace-123")

            assert result.scene_label.value == scene_name
            assert result.scene_confidence == 0.9
            assert "unknown_scene" not in result.warnings

    def test_unknown_scene_gets_low_confidence_and_warning(self):
        """场景未知时置信度应为 0.35，且有 unknown_scene 警告"""
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/random_name.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=100,
            height=100,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        item = ImageInput(image=np.zeros((100, 100)), meta=meta)
        result = BaselineSceneAnalyzer().analyze(item, "trace-123")

        assert result.scene_label == SceneLabel.UNKNOWN
        assert result.scene_confidence == 0.35
        assert "unknown_scene" in result.warnings

    def test_sensor_type_does_not_affect_confidence(self):
        """传感器类型（IR/SAR/UNKNOWN）不应影响场景置信度"""
        for sensor in (SensorType.IR, SensorType.SAR, SensorType.UNKNOWN):
            meta = FrameMeta(
                frame_id="test",
                image_path=Path("/fake/urban_image.png"),
                label_path=Path("/fake/label.txt"),
                split=Split.TEST,
                width=100,
                height=100,
                sensor_type=sensor,
                scene_label=SceneLabel.UNKNOWN,
                sha256=VALID_SHA256,
                process_version="v1",
            )
            item = ImageInput(image=np.zeros((100, 100)), meta=meta)
            result = BaselineSceneAnalyzer().analyze(item, "trace-123")
            
            assert result.scene_confidence == 0.9, f"sensor={sensor} 不应影响置信度"
            assert result.sensor_type == sensor
            assert "unknown_scene" not in result.warnings

    def test_empty_image_does_not_crash(self):
        """空图像数组不应导致崩溃（注意：width/height 必须 >0）"""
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
        # 图像数组为空
        item = ImageInput(image=np.zeros((0, 0)), meta=meta)
        result = BaselineSceneAnalyzer().analyze(item, "trace-123")
        
        assert isinstance(result, SceneResult)
        assert result.scene_confidence in (0.35, 0.9)

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_scene_handles_non_finite_pixels_deterministically(self, value):
        """SceneAnalyzer 不读取像素，遇到 NaN/Inf 时仍按 metadata/filename 返回确定结果"""
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/ir_air_nonfinite.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=10,
            height=10,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        item = ImageInput(
            meta=meta,
            image=np.full((10, 10), value, dtype=np.float32),
        )

        result = BaselineSceneAnalyzer().analyze(item, "trace_non_finite")

        assert result.scene_label == SceneLabel.AIR
        assert result.sensor_type == SensorType.IR
        assert result.scene_confidence == 0.9
        assert result.warnings == ()
    def test_scene_sensor_warning_combinations(self):
        """测试 scene_known 和 sensor_known 的四种组合警告"""
        # 1. 已知场景 + 已知传感器 -> 无警告
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/air_image.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=100,
            height=100,
            sensor_type=SensorType.IR,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        item = ImageInput(image=np.zeros((100, 100)), meta=meta)
        result = BaselineSceneAnalyzer().analyze(item, "trace-123")
        assert result.scene_confidence == 0.9
        assert result.warnings == ()

        # 2. 已知场景 + 未知传感器 -> 只有 unknown_sensor
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/air_image.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=100,
            height=100,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        item = ImageInput(image=np.zeros((100, 100)), meta=meta)
        result = BaselineSceneAnalyzer().analyze(item, "trace-123")
        assert result.scene_confidence == 0.9
        assert result.warnings == ("unknown_sensor",)

        # 3. 未知场景 + 已知传感器 -> 只有 unknown_scene
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/random.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=100,
            height=100,
            sensor_type=SensorType.IR,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        item = ImageInput(image=np.zeros((100, 100)), meta=meta)
        result = BaselineSceneAnalyzer().analyze(item, "trace-123")
        assert result.scene_confidence == 0.35
        assert result.warnings == ("unknown_scene",)

        # 4. 未知场景 + 未知传感器 -> 两个警告都有，顺序固定
        meta = FrameMeta(
            frame_id="test",
            image_path=Path("/fake/random.png"),
            label_path=Path("/fake/label.txt"),
            split=Split.TEST,
            width=100,
            height=100,
            sensor_type=SensorType.UNKNOWN,
            scene_label=SceneLabel.UNKNOWN,
            sha256=VALID_SHA256,
            process_version="v1",
        )
        item = ImageInput(image=np.zeros((100, 100)), meta=meta)
        result = BaselineSceneAnalyzer().analyze(item, "trace-123")
        assert result.scene_confidence == 0.35
        assert result.warnings == ("unknown_scene", "unknown_sensor")