import argparse
import os
import torch
import torch.nn as nn
from torchvision.models import resnet18

def main():
    parser = argparse.ArgumentParser(description="导出场景分类模型为 ONNX")
    parser.add_argument("--model_dir", required=True, help="模型目录（如 artifacts/models/scene/scene_v1）")
    parser.add_argument("--output", required=True, help="输出 ONNX 文件路径（如 scene_v1.onnx）")
    args = parser.parse_args()

    model_path = os.path.join(args.model_dir, "model.pth")
    print(f"加载模型: {model_path}")

    # 1. 重建模型结构
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 4)

    # 2. 加载权重
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    print("模型加载成功")

    # 3. 创建示例输入（与训练时一致：单通道、224x224）
    dummy_input = torch.randn(1, 1, 224, 224)

    # 4. 导出 ONNX
    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    print(f"ONNX 导出成功: {args.output}")
    print(f"输入名: input, 形状: (batch, 1, 224, 224)")
    print(f"输出名: output, 形状: (batch, 4)")

    # 5. 快速验证
    try:
        import onnx
        import onnxruntime as ort
        model_onnx = onnx.load(args.output)
        onnx.checker.check_model(model_onnx)
        print("ONNX 验证通过")

        session = ort.InferenceSession(args.output)
        inputs = {session.get_inputs()[0].name: dummy_input.numpy()}
        outputs = session.run(None, inputs)
        print(f"ONNX Runtime 推理成功，输出形状: {outputs[0].shape}")
    except ImportError:
        print("提示: 未安装 onnx/onnxruntime，跳过验证。")

if __name__ == "__main__":
    main()