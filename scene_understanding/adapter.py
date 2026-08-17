import torch
from PIL import Image
import numpy as np
from common.contracts import ImageInput, SceneResult, SceneLabel, SensorType
from scene_understanding.preprocessing import build_scene_evaluation_transform

class PixelSceneAnalyzer:
    def __init__(self, model_path, device='cpu', model_version='scene_v1'):
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        self.device = device
        self.model_version = model_version.strip()

        # 加载模型
        from scene_understanding.model import build_scene_model, load_scene_weights
        model = build_scene_model(num_classes=4, input_channels=1)

        state_dict = load_scene_weights(model_path, device=device)
        model.load_state_dict(state_dict)
        self.model = model.to(device)
        self.model.eval()

        # 预处理（与训练保持一致：灰度图 -> resize -> tensor -> 归一化）
        self.transform = build_scene_evaluation_transform()

        # 标签映射
        self.idx_to_label = {0: 'air', 1: 'sea', 2: 'urban', 3: 'forest'}

    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        # 1. 确保图像是 PIL Image
        image = item.image
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # 2. 预处理
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 3. 推理
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        # 4. 转换结果
        scene_label_str = self.idx_to_label[predicted.item()]
        scene_label = SceneLabel(scene_label_str)
        scene_confidence = confidence.item()

        # 5. 传感器类型从元数据获取
        sensor = item.meta.sensor_type

        # 6. 返回 SceneResult
        return SceneResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            scene_label=scene_label,
            sensor_type=sensor,
            scene_confidence=scene_confidence,
            model_version=self.model_version,
            warnings=(),
        )
