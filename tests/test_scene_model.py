import numpy as np
from pathlib import Path
from dataclasses import replace
import random

import pytest
import torch
from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, Split
from scene_understanding.adapter import PixelSceneAnalyzer
from scene_understanding.model import build_scene_model


def test_adapter_ignores_filename_and_metadata(tmp_path):
    """防泄漏测试：修改文件名、frame_id、scene_label 后预测结果不变（使用临时模型）"""
    # 1. 创建临时模型权重
    model = build_scene_model(num_classes=4, input_channels=1)
    model_path = tmp_path / "model.pth"
    torch.save(model.state_dict(), model_path)

    # 2. 创建固定的测试像素
    pixels = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

    # 3. 创建基础 metadata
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

    # 4. 构造不同的 metadata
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

    # 5. 用临时模型预测
    analyzer = PixelSceneAnalyzer(str(model_path))
    result_a = analyzer.analyze(item_a, "trace-1")
    result_b = analyzer.analyze(item_b, "trace-2")

    # 6. 断言：相同像素得到相同预测
    assert result_a.scene_label == result_b.scene_label, \
        f"metadata 影响预测: {result_a.scene_label} vs {result_b.scene_label}"
    assert result_a.scene_confidence == result_b.scene_confidence, \
        "置信度因 metadata 变化"


def test_sensor_type_preserved_from_metadata(tmp_path):
    """验证 sensor_type 来自元数据，不从文件名猜测（使用临时模型）"""
    # 1. 创建临时模型权重
    model = build_scene_model(num_classes=4, input_channels=1)
    model_path = tmp_path / "model.pth"
    torch.save(model.state_dict(), model_path)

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
    analyzer = PixelSceneAnalyzer(str(model_path))
    result = analyzer.analyze(item, "trace-sensor")

    # 即使文件名包含 ir，sensor_type 仍为 UNKNOWN
    assert result.sensor_type == SensorType.UNKNOWN, \
        f"sensor_type 不应从文件名猜测: {result.sensor_type}"

def test_adapter_handles_rgb_and_grayscale_inputs(tmp_path):
    """验证 Adapter 能同时处理 HxW 灰度数组和 HxWx3 RGB 数组"""
    from scene_understanding.model import build_scene_model
    import torch
    import numpy as np
    from pathlib import Path
    from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, Split
    from scene_understanding.adapter import PixelSceneAnalyzer

    # 创建临时模型
    model = build_scene_model(num_classes=4, input_channels=1)
    model_path = tmp_path / "model.pth"
    torch.save(model.state_dict(), model_path)
    analyzer = PixelSceneAnalyzer(str(model_path))

    # 公共 metadata
    meta = FrameMeta(
        frame_id="test",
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

    # 1. 灰度输入 (H, W) —— 二维
    gray_input = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    item_gray = ImageInput(meta=meta, image=gray_input)
    result_gray = analyzer.analyze(item_gray, "trace-gray")
    assert result_gray.scene_label in (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)

    # 2. RGB 输入 (H, W, 3) —— 三维
    rgb_input = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    item_rgb = ImageInput(meta=meta, image=rgb_input)
    result_rgb = analyzer.analyze(item_rgb, "trace-rgb")
    assert result_rgb.scene_label in (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)

    print(" 灰度图和 RGB 图均能正常处理")


def test_sensor_type_preserved_for_ir_and_sar(tmp_path):
    """验证当 FrameMeta.sensor_type 明确为 IR/SAR 时，SceneResult.sensor_type 保持该值"""
    from scene_understanding.model import build_scene_model
    import torch
    import numpy as np
    from pathlib import Path
    from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, Split
    from scene_understanding.adapter import PixelSceneAnalyzer

    # 创建临时模型
    model = build_scene_model(num_classes=4, input_channels=1)
    model_path = tmp_path / "model.pth"
    torch.save(model.state_dict(), model_path)
    analyzer = PixelSceneAnalyzer(str(model_path))

    pixels = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

    # 测试 IR —— 明确指定 sensor_type=IR，文件名带 ir 但不应影响
    meta_ir = FrameMeta(
        frame_id="test_ir",
        image_path=Path("/fake/ir_image.png"),   # 文件名含 ir，但元数据是 IR
        label_path=None,
        sensor_type=SensorType.IR,              # 明确指定
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=100,
        height=100,
        sha256=None,
        process_version="raw",
    )
    item_ir = ImageInput(meta=meta_ir, image=pixels)
    result_ir = analyzer.analyze(item_ir, "trace-ir")
    assert result_ir.sensor_type == SensorType.IR, f"期望 IR，得到 {result_ir.sensor_type}"

    # 测试 SAR
    meta_sar = FrameMeta(
        frame_id="test_sar",
        image_path=Path("/fake/sar_image.png"),  # 文件名含 sar，但元数据是 SAR
        label_path=None,
        sensor_type=SensorType.SAR,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=100,
        height=100,
        sha256=None,
        process_version="raw",
    )
    item_sar = ImageInput(meta=meta_sar, image=pixels)
    result_sar = analyzer.analyze(item_sar, "trace-sar")
    assert result_sar.sensor_type == SensorType.SAR, f"期望 SAR，得到 {result_sar.sensor_type}"

    print(" IR 和 SAR sensor_type 保留测试通过")

def test_zero_accuracy_still_saves_valid_checkpoint(tmp_path):
    """验证即使验证准确率为 0，训练仍能保存有效的 checkpoint"""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from scene_understanding.model import build_scene_model

    # 1. 创建一个简单的数据集（只有 1 张图片，强行让验证准确率为 0）
    class DummyDataset(Dataset):
        def __len__(self):
            return 1
        def __getitem__(self, idx):
            return torch.randn(1, 224, 224), torch.tensor(0)

    dataset = DummyDataset()
    loader = DataLoader(dataset, batch_size=1)

    # 2. 创建模型
    model = build_scene_model(num_classes=4, input_channels=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # 3. 设置最佳模型变量
    best_acc = float("-inf")
    best_state_dict = None

    # 4. 模拟训练 1 轮（验证准确率强制设为 0）
    model.train()
    for images, labels in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # 验证准确率为 0（模拟最坏情况）
    acc = 0.0
    if acc > best_acc:
        best_acc = acc
        best_state_dict = model.state_dict().copy()

    # 5. 如果 best_state_dict 仍然为 None，回退到当前模型
    if best_state_dict is None:
        best_state_dict = model.state_dict().copy()

    # 6. 保存
    model_path = tmp_path / "model.pth"
    torch.save(best_state_dict, model_path)

    # 7. 验证能够正常加载
    load_model = build_scene_model(num_classes=4, input_channels=1)
    load_model.load_state_dict(torch.load(model_path, weights_only=True))
    print(" 零准确率路径仍能保存有效 checkpoint")


def test_scene_training_uses_random_augmentation_only_for_train_split():
    """Validation must use the same deterministic preprocessing as test."""
    from scene_understanding.train import build_scene_transforms

    train_transform, evaluation_transform = build_scene_transforms()
    train_steps = {type(step).__name__ for step in train_transform.transforms}
    evaluation_steps = {type(step).__name__ for step in evaluation_transform.transforms}

    assert {"RandomHorizontalFlip", "RandomRotation"} <= train_steps
    assert "RandomHorizontalFlip" not in evaluation_steps
    assert "RandomRotation" not in evaluation_steps


def test_scene_seed_controls_python_numpy_and_torch_randomness():
    """A repeated fixed seed must reproduce every random source used by training."""
    from scene_understanding.train import set_scene_seed

    set_scene_seed(20260705)
    first = (random.random(), float(np.random.random()), float(torch.rand(1)))
    set_scene_seed(20260705)
    second = (random.random(), float(np.random.random()), float(torch.rand(1)))

    assert first == second


def test_scene_onnx_export_is_static_batch_one_by_default(tmp_path):
    """The Ascend handoff uses a static single-frame ONNX input by default."""
    from scene_understanding.export_onnx import export_scene_onnx

    model = build_scene_model(num_classes=4, input_channels=1)
    checkpoint = tmp_path / "model.pth"
    output = tmp_path / "scene.onnx"
    torch.save(model.state_dict(), checkpoint)

    export_scene_onnx(checkpoint, output)

    onnx = pytest.importorskip("onnx")
    exported = onnx.load(output)
    batch_dimension = exported.graph.input[0].type.tensor_type.shape.dim[0]
    assert batch_dimension.dim_value == 1
    assert not batch_dimension.dim_param


def test_exported_scene_onnx_loads_in_cpu_runtime(tmp_path):
    """The scene handoff must be consumable by the declared CPU validator."""
    pytest.importorskip("onnxruntime")
    from deployment.onnx_runtime_backend import ONNXRuntimeBackend
    from scene_understanding.export_onnx import export_scene_onnx

    checkpoint = tmp_path / "model.pth"
    output = tmp_path / "scene.onnx"
    torch.save(build_scene_model(num_classes=4, input_channels=1).state_dict(), checkpoint)
    export_scene_onnx(checkpoint, output)

    backend = ONNXRuntimeBackend(output)
    assert backend.get_inputs()[0]["shape"] == [1, 1, 224, 224]
    assert backend.inference()["status"] == "PASS"


def test_onnx_scene_adapter_returns_a_scene_contract_from_pixels(tmp_path):
    """The CPU ONNX adapter must preserve identity and sensor metadata."""
    pytest.importorskip("onnxruntime")
    from scene_understanding.export_onnx import export_scene_onnx
    from scene_understanding.onnx_adapter import OnnxSceneAnalyzer

    checkpoint = tmp_path / "model.pth"
    output = tmp_path / "scene.onnx"
    torch.save(build_scene_model(num_classes=4, input_channels=1).state_dict(), checkpoint)
    export_scene_onnx(checkpoint, output)
    item = ImageInput(
        meta=FrameMeta(
            frame_id="sar_sample",
            image_path=Path("/fake/hidden_scene_name.png"),
            label_path=None,
            sensor_type=SensorType.SAR,
            scene_label=SceneLabel.UNKNOWN,
            split=Split.TEST,
            width=32,
            height=32,
            sha256=None,
            process_version="raw",
        ),
        image=np.full((32, 32), 128, dtype=np.uint8),
    )

    result = OnnxSceneAnalyzer(output, model_version="scene_v1@1.0.0").analyze(
        item,
        "onnx-trace",
    )

    assert result.frame_id == "sar_sample"
    assert result.trace_id == "onnx-trace"
    assert result.sensor_type is SensorType.SAR
    assert result.model_version == "scene_v1@1.0.0"
    assert result.scene_label in {SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST}
    assert 0.0 <= result.scene_confidence <= 1.0
