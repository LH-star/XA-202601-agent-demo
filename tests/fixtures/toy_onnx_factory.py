"""
pytest测试用toy ONNX生成器

不提交onnx文件
运行时临时生成
"""

import onnx
from onnx import helper
from onnx import TensorProto


def create_toy_onnx(path):
    """
    创建:

    input:
        [1,3,224,224]

    output:
        [1,3,224,224]

    y=x+1
    """

    input_tensor = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        [1, 3, 224, 224]
    )

    output_tensor = helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        [1, 3, 224, 224]
    )

    node = helper.make_node(
        "Add",
        [
            "input",
            "const"
        ],
        [
            "output"
        ]
    )

    const_tensor = helper.make_tensor(
        name="const",
        data_type=TensorProto.FLOAT,
        dims=[1],
        vals=[1.0]
    )

    graph = helper.make_graph(
        [
            node
        ],
        "toy_graph",
        [
            input_tensor
        ],
        [
            output_tensor
        ],
        initializer=[
            const_tensor
        ]
    )

    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17)
        ]
    )

    onnx.checker.check_model(
        model
    )

    onnx.save(
        model,
        path
    )