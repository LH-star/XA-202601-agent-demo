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


MODEL_PATH = "toy.onnx"



def test_benchmark_run():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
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



def test_benchmark_time():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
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



def test_benchmark_order():

    backend = ONNXRuntimeBackend(
        MODEL_PATH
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