import torch
import torch.nn as nn
from torchvision.models import resnet18


def load_scene_weights(path, device: str = "cpu"):
    """Load a state dict without permitting arbitrary pickle objects."""
    return torch.load(path, map_location=torch.device(device), weights_only=True)

def build_scene_model(num_classes=4, input_channels=1):
    """创建四类场景分类模型
    
    Args:
        num_classes: 输出类别数，默认4（air/sea/urban/forest）
        input_channels: 输入通道数，默认1（灰度图）
    
    Returns:
        nn.Module: 配置好的 ResNet18 模型
    """
    model = resnet18(weights=None)
    
    # 修改第一层：适配单通道/灰度图输入
    model.conv1 = nn.Conv2d(
        input_channels, 
        64, 
        kernel_size=7, 
        stride=2, 
        padding=3, 
        bias=False
    )
    
    # 修改最后一层：适配4类别输出
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    return model
