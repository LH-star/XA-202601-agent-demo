"""
Toy ONNX 模型工厂（纯 ONNX，无需 torch）
"""

import onnx
import onnx.helper as helper
import onnx.checker as checker
from onnx import TensorProto
from pathlib import Path


def create_toy_onnx(output_path, opset_version=17, input_shape=None):
    """
    创建 toy ONNX 模型文件（恒等映射）

    Args:
        output_path: 输出路径
        opset_version: ONNX opset 版本
        input_shape: 输入形状，默认 [1, 3, 224, 224]
    """
    if input_shape is None:
        input_shape = [1, 3, 224, 224]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 创建输入张量
    input_tensor = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        input_shape
    )

    # 创建输出张量
    output_tensor = helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        input_shape
    )

    # 创建恒等节点
    identity_node = helper.make_node(
        "Identity",
        inputs=["input"],
        outputs=["output"],
        name="identity_node"
    )

    # 创建图
    graph = helper.make_graph(
        [identity_node],
        "toy_model",
        [input_tensor],
        [output_tensor]
    )

    # 创建模型
    model = helper.make_model(
        graph,
        producer_name="onnx_checker_test",
        opset_imports=[helper.make_opsetid("", opset_version)]
    )

    # 验证模型
    checker.check_model(model)

    # 保存模型
    onnx.save(model, str(output_path))
    return output_path


def create_toy_onnx_with_dynamic_batch(output_path, opset_version=17):
    """创建支持动态 batch 的模型"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    input_tensor = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        ["batch_size", 3, 224, 224]
    )

    output_tensor = helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        ["batch_size", 3, 224, 224]
    )

    identity_node = helper.make_node(
        "Identity",
        inputs=["input"],
        outputs=["output"],
        name="identity_node"
    )

    graph = helper.make_graph(
        [identity_node],
        "toy_model_dynamic_batch",
        [input_tensor],
        [output_tensor]
    )

    model = helper.make_model(
        graph,
        producer_name="onnx_checker_test",
        opset_imports=[helper.make_opsetid("", opset_version)]
    )

    checker.check_model(model)
    onnx.save(model, str(output_path))
    return output_path


def create_toy_onnx_with_dynamic_shape(output_path, opset_version=17):
    """创建支持动态 height/width 的模型"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    input_tensor = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        [1, 3, "height", "width"]
    )

    output_tensor = helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        [1, 3, "height", "width"]
    )

    identity_node = helper.make_node(
        "Identity",
        inputs=["input"],
        outputs=["output"],
        name="identity_node"
    )

    graph = helper.make_graph(
        [identity_node],
        "toy_model_dynamic_shape",
        [input_tensor],
        [output_tensor]
    )

    model = helper.make_model(
        graph,
        producer_name="onnx_checker_test",
        opset_imports=[helper.make_opsetid("", opset_version)]
    )

    checker.check_model(model)
    onnx.save(model, str(output_path))
    return output_path


def create_toy_onnx_with_multi_input_output(output_path, opset_version=17):
    """创建多输入多输出的模型"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    input1 = helper.make_tensor_value_info(
        "input1", TensorProto.FLOAT, [1, 3, 224, 224]
    )
    input2 = helper.make_tensor_value_info(
        "input2", TensorProto.FLOAT, [1, 3, 224, 224]
    )

    output1 = helper.make_tensor_value_info(
        "output1", TensorProto.FLOAT, [1, 3, 224, 224]
    )
    output2 = helper.make_tensor_value_info(
        "output2", TensorProto.FLOAT, [1, 3, 224, 224]
    )

    add_node = helper.make_node(
        "Add",
        inputs=["input1", "input2"],
        outputs=["output1"],
        name="add_node"
    )

    sub_node = helper.make_node(
        "Sub",
        inputs=["input1", "input2"],
        outputs=["output2"],
        name="sub_node"
    )

    graph = helper.make_graph(
        [add_node, sub_node],
        "toy_model_multi_io",
        [input1, input2],
        [output1, output2]
    )

    model = helper.make_model(
        graph,
        producer_name="onnx_checker_test",
        opset_imports=[helper.make_opsetid("", opset_version)]
    )

    checker.check_model(model)
    onnx.save(model, str(output_path))
    return output_path