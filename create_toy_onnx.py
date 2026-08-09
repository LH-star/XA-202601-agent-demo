import torch
import torch.nn as nn

# 一个最简单的模型：输入乘以2
class ToyModel(nn.Module):
    def forward(self, x):
        return x * 2

model = ToyModel()
model.eval()

# 假输入
dummy = torch.randn(1, 3, 224, 224)

# 导出 ONNX
torch.onnx.export(
    model,
    dummy,
    "toy.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17
)

print("toy.onnx 导出成功！")