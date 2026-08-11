"""
ONNX Runtime Benchmark 测试

覆盖：
1. benchmark执行
2. warmup/repeat
3. 时间统计
"""

from deployment.onnx_runtime_backend import (
    ONNXRuntimeBackend
)
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")


from tests.fixtures.toy_onnx_factory import (
    create_toy_onnx
)


@pytest.fixture
def toy_model(tmp_path):

    path = tmp_path / "toy.onnx"

    create_toy_onnx(
        str(path)
    )

    return str(path)





def test_benchmark_run(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )


    result = backend.benchmark(
        warmup=2,
        repeat=5
    )


    assert (
        result["warmup"]
        ==
        2
    )


    assert (
        result["repeat"]
        ==
        5
    )



def test_benchmark_time(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )


    result = backend.benchmark(
        warmup=2,
        repeat=5
    )


    assert (
        result["avg_ms"]
        >
        0
    )


    assert (
        result["min_ms"]
        >
        0
    )


    assert (
        result["max_ms"]
        >
        0
    )



def test_benchmark_order(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )


    result = backend.benchmark(
        warmup=2,
        repeat=5
    )


    assert (
        result["min_ms"]
        <=
        result["avg_ms"]
    )


    assert (
        result["avg_ms"]
        <=
        result["max_ms"]
    )