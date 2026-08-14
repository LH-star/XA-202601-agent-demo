import torch
import torch.nn as nn
from pathlib import Path


class ToyModel(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


def main():

    model = ToyModel()

    model.eval()


    dummy_input = torch.randn(
        1,
        3,
        224,
        224
    )


    # 当前项目根目录
    project_root = Path(__file__).resolve().parents[2]


    # 输出目录
    output_dir = (
        project_root
        /
        "artifacts"
        /
        "models"
        /
        "deployment"
        /
        "toy"
    )


    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    output_model = (
        output_dir
        /
        "toy.onnx"
    )


    torch.onnx.export(
        model,
        dummy_input,
        str(output_model),
        input_names=[
            "input"
        ],
        output_names=[
            "output"
        ],
        opset_version=18
    )


    print(
        "Toy ONNX created:"
    )

    print(
        output_model
    )



if __name__ == "__main__":
    main()