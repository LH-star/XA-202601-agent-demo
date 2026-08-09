"""
ONNX Runtime Backend 测试
"""

import os

from deployment.onnx_runtime_backend import (
    ONNXRuntimeBackend
)


MODEL_PATH = "toy.onnx"



def test_model_exists():

    assert os.path.isfile(
        MODEL_PATH
    )



def test_onnxruntime_load():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
    )

    inputs = backend.get_inputs()

    outputs = backend.get_outputs()


    assert len(inputs) > 0

    assert len(outputs) > 0



def test_input_information():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
    )

    info = backend.get_inputs()[0]


    assert info["name"] == "input"


    assert info["shape"] == [
        1,
        3,
        224,
        224
    ]



def test_output_information():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
    )

    info = backend.get_outputs()[0]


    assert info["name"] == "output"


    assert info["shape"] == [
        1,
        3,
        224,
        224
    ]



def test_cpu_inference():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
    )

    result = backend.inference()


    assert result["status"] == "PASS"



def test_output_finite():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
    )

    result = backend.inference()


    assert (
        result["output_check"]["status"]
        ==
        "PASS"
    )