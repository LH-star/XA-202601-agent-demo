"""
ONNX Runtime Backend 测试
"""

import os
import subprocess
import sys
import json
import hashlib

import numpy as np
import pytest

# 先检查依赖，再导入
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

# 依赖检查通过后才导入
from deployment.onnx_runtime_backend import ONNXRuntimeBackend
from tests.fixtures.toy_onnx_factory import (
    create_toy_onnx,
    create_toy_onnx_with_dynamic_batch,
    create_toy_onnx_with_dynamic_shape,
    create_toy_onnx_with_multi_input_output,
)


@pytest.fixture
def toy_model(tmp_path):
    path = tmp_path / "toy.onnx"
    create_toy_onnx(str(path))
    return str(path)


@pytest.fixture
def toy_model_dynamic(tmp_path):
    path = tmp_path / "toy_dynamic.onnx"
    create_toy_onnx_with_dynamic_batch(str(path))
    return str(path)


def test_model_exists(toy_model):
    assert os.path.isfile(toy_model)


def test_onnxruntime_load(toy_model):
    backend = ONNXRuntimeBackend(toy_model)
    inputs = backend.get_inputs()
    outputs = backend.get_outputs()

    assert len(inputs) > 0
    assert len(outputs) > 0


def test_input_information(toy_model):
    backend = ONNXRuntimeBackend(toy_model)
    info = backend.get_inputs()[0]

    assert info["name"] == "input"
    assert info["shape"] == [1, 3, 224, 224]


def test_output_information(toy_model):
    backend = ONNXRuntimeBackend(toy_model)
    info = backend.get_outputs()[0]

    assert info["name"] == "output"
    assert info["shape"] == [1, 3, 224, 224]


def test_cpu_inference(toy_model):
    backend = ONNXRuntimeBackend(toy_model)
    result = backend.inference()

    assert result["status"] == "PASS"


def test_runtime_backend_runs_the_callers_exact_finite_input(toy_model):
    """Typed adapters must not be forced through random smoke input generation."""
    backend = ONNXRuntimeBackend(toy_model)
    value = np.full((1, 3, 224, 224), 0.25, dtype=np.float32)

    outputs = backend.run(value)

    assert len(outputs) == 1
    assert outputs[0].shape == value.shape
    assert np.allclose(outputs[0], value)


def test_output_finite(toy_model):
    backend = ONNXRuntimeBackend(toy_model)
    result = backend.inference()

    assert result["output_check"]["status"] == "PASS"


def test_runtime_reference_uses_the_declared_input_and_output(toy_model, tmp_path):
    """Parity must run the model with the exact input that produced expected output."""
    backend = ONNXRuntimeBackend(toy_model)
    reference_input = np.arange(1 * 3 * 224 * 224, dtype=np.float32).reshape(1, 3, 224, 224)
    input_path = tmp_path / "input.npy"
    output_path = tmp_path / "output.npy"
    np.save(input_path, reference_input)
    np.save(output_path, reference_input)

    result = backend.inference(
        reference={
            "enabled": True,
            "input": str(input_path),
            "output": str(output_path),
        },
        require_reference=True,
    )

    assert result["status"] == "PASS"
    assert result["compare"]["status"] == "PASS"


def test_formal_runtime_rejects_missing_reference_artifacts(toy_model):
    """A formal ONNX handoff cannot claim parity without saved input and output."""
    result = ONNXRuntimeBackend(toy_model).inference(require_reference=True)

    assert result["status"] == "FAIL"
    assert result["compare"]["status"] == "FAIL"
    assert "reference" in result["compare"]["reason"]


def test_formal_check_command_rejects_missing_runtime_reference(tmp_path):
    """The CLI must not convert a missing formal parity check into a PASS."""
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model))
    sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
    spec = tmp_path / "formal.yaml"
    spec.write_text(
        f"""
artifact_path: {model.name}
opset_version: 17
sha256: {sha256}
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
runtime_check:
  enabled: false
""",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"

    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model",
            str(model),
            "--spec",
            str(spec),
            "--artifact-kind",
            "formal",
            "--report",
            str(report),
        ],
        capture_output=True,
        text=True,
    )

    assert process.returncode != 0
    runtime_check = next(item for item in json.loads(report.read_text(encoding="utf-8"))["checks"] if item["name"] == "runtime_test")
    assert runtime_check["status"] == "FAIL"


def test_formal_check_command_resolves_reference_paths_from_spec_directory(tmp_path):
    """A portable handoff may keep reference arrays beside its model spec."""
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model))
    reference = np.full((1, 3, 224, 224), 0.25, dtype=np.float32)
    np.save(tmp_path / "reference_input.npy", reference)
    np.save(tmp_path / "reference_output.npy", reference)
    sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
    spec = tmp_path / "formal.yaml"
    spec.write_text(
        f"""
artifact_path: {model.name}
opset_version: 17
sha256: {sha256}
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
runtime_check:
  enabled: true
  input: reference_input.npy
  output: reference_output.npy
  atol: 1.0e-5
  rtol: 0.001
""",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"

    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model",
            str(model),
            "--spec",
            str(spec),
            "--artifact-kind",
            "formal",
            "--report",
            str(report),
        ],
        capture_output=True,
        text=True,
    )

    assert process.returncode == 0, process.stderr
    runtime_check = next(
        item
        for item in json.loads(report.read_text(encoding="utf-8"))["checks"]
        if item["name"] == "runtime_test"
    )
    assert runtime_check["status"] == "PASS"


# ==========================
# check_onnx failure tests
# ==========================

def test_invalid_onnx_file_fail(tmp_path):
    bad_model = tmp_path / "bad.onnx"
    bad_model.write_bytes(b"not an onnx model")

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: bad.onnx
opset_version: 17
sha256:
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(bad_model),
            "--spec", str(spec),
            "--artifact-kind", "toy",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0


def test_sha256_mismatch_fail(tmp_path):
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model))

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: toy.onnx
opset_version: 17
sha256: wrong_hash
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(model),
            "--spec", str(spec),
            "--artifact-kind", "formal",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0


def test_opset_mismatch_fail(tmp_path):
    """测试 opset 不匹配时失败"""
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model), opset_version=17)

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: toy.onnx
opset_version: 18
sha256:
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(model),
            "--spec", str(spec),
            "--artifact-kind", "toy",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0

    data = json.loads(report.read_text(encoding="utf-8"))
    opset_check = next(
        (c for c in data.get("checks", []) if c.get("name") == "opset_check"),
        None
    )
    assert opset_check is not None
    assert opset_check["status"] == "FAIL"


def test_formal_missing_sha256_fail(tmp_path):
    """测试 formal 模型缺少 SHA256 时失败"""
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model))

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: toy.onnx
opset_version: 17
sha256:
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(model),
            "--spec", str(spec),
            "--artifact-kind", "formal",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0

    data = json.loads(report.read_text(encoding="utf-8"))
    sha_check = next(
        (c for c in data.get("checks", []) if c.get("name") == "sha256_check"),
        None
    )
    assert sha_check is not None
    assert sha_check["status"] == "FAIL"


def test_toy_without_sha256_allowed(tmp_path):
    """toy 模型缺少 SHA256 允许通过"""
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model))

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: toy.onnx
opset_version: 17
sha256:
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(model),
            "--spec", str(spec),
            "--artifact-kind", "toy",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode == 0

    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["artifact_kind"] == "toy"
    sha_check = next(
        (c for c in data.get("checks", []) if c.get("name") == "sha256_check"),
        None
    )
    assert sha_check is not None
    assert sha_check["status"] == "PASS"
    assert "actual_sha256" in sha_check


def test_dynamic_shape_allowed(tmp_path):
    """动态 shape 应该允许通过"""
    model = tmp_path / "toy.onnx"
    create_toy_onnx_with_dynamic_shape(str(model))

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: toy.onnx
opset_version: 17
sha256:
inputs:
  - name: input
    shape: [1, 3, -1, -1]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, -1, -1]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(model),
            "--spec", str(spec),
            "--artifact-kind", "toy",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode == 0

    data = json.loads(report.read_text(encoding="utf-8"))
    input_check = next(
        (c for c in data.get("checks", []) if c.get("name") == "input_check"),
        None
    )
    assert input_check is not None
    assert input_check["status"] == "PASS"


def test_multi_tensor_schema_rejected():
    """多输入输出应该被拒绝"""
    from deployment.check_onnx import check_tensor_list_v1

    model_tensors = [
        {"name": "input1", "shape": [1, 3, 224, 224], "dtype": "float32"},
        {"name": "input2", "shape": [1, 3, 224, 224], "dtype": "float32"}
    ]

    spec_tensors = [
        {"name": "input1", "shape": [1, 3, 224, 224], "dtype": "float32"},
        {"name": "input2", "shape": [1, 3, 224, 224], "dtype": "float32"}
    ]

    result = check_tensor_list_v1(model_tensors, spec_tensors, kind="input")
    assert result["status"] == "FAIL"
    assert result["reason"] == "unsupported_schema"


def test_dtype_mapping():
    from deployment.check_onnx import normalize_dtype

    assert normalize_dtype("tensor(float)") == "float32"
    assert normalize_dtype("float32") == "float32"
    assert normalize_dtype("int64") == "int64"


def test_input_name_mismatch_fail(tmp_path):
    """输入名称不匹配应该失败"""
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model))

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: toy.onnx
opset_version: 17
sha256:
inputs:
  - name: wrong_name
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: output
    shape: [1, 3, 224, 224]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(model),
            "--spec", str(spec),
            "--artifact-kind", "toy",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0


def test_output_name_mismatch_fail(tmp_path):
    """输出名称不匹配应该失败"""
    model = tmp_path / "toy.onnx"
    create_toy_onnx(str(model))

    spec = tmp_path / "spec.yaml"
    spec.write_text("""
artifact_path: toy.onnx
opset_version: 17
sha256:
inputs:
  - name: input
    shape: [1, 3, 224, 224]
    dtype: float32
outputs:
  - name: wrong_name
    shape: [1, 3, 224, 224]
    dtype: float32
""", encoding="utf-8")

    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",
            "--model", str(model),
            "--spec", str(spec),
            "--artifact-kind", "toy",
            "--report", str(report)
        ],
        capture_output=True,
        text=True
    )

    assert result.returncode != 0
