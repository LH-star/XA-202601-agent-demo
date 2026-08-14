"""
ONNX Runtime Benchmark 测试
"""

import pytest

# 先检查依赖，再导入
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

# 依赖检查通过后才导入
from deployment.onnx_runtime_backend import ONNXRuntimeBackend
from tests.fixtures.toy_onnx_factory import create_toy_onnx


@pytest.fixture
def toy_model(tmp_path):
    path = tmp_path / "toy.onnx"
    create_toy_onnx(str(path))
    return str(path)


@pytest.fixture
def backend(toy_model):
    return ONNXRuntimeBackend(toy_model)


def test_benchmark_run(toy_model):
    backend = ONNXRuntimeBackend(toy_model)

    result = backend.benchmark(warmup=2, repeat=5)

    assert result["warmup"] == 2
    assert result["repeat"] == 5


def test_benchmark_time(toy_model):
    backend = ONNXRuntimeBackend(toy_model)

    result = backend.benchmark(warmup=2, repeat=5)

    assert result["avg_ms"] > 0
    assert result["min_ms"] > 0
    assert result["max_ms"] > 0


def test_benchmark_order(toy_model):
    backend = ONNXRuntimeBackend(toy_model)

    result = backend.benchmark(warmup=2, repeat=5)

    assert result["min_ms"] <= result["avg_ms"]
    assert result["avg_ms"] <= result["max_ms"]


def test_benchmark_has_p95_and_fps(backend):
    result = backend.benchmark(warmup=2, repeat=10)

    assert "p95_ms" in result
    assert "fps" in result
    assert result["p95_ms"] > 0
    assert result["fps"] > 0


def test_benchmark_environment(backend):
    result = backend.benchmark(warmup=2, repeat=10)

    assert "environment" in result
    env = result["environment"]
    assert "platform" in env
    assert "python" in env
    assert "onnxruntime" in env
    assert "providers" in env