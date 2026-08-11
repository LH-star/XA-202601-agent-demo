"""
ONNX Runtime Backend 测试
"""

import os
import subprocess
import sys

from deployment.onnx_runtime_backend import (
    ONNXRuntimeBackend
)


import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")


from deployment.onnx_runtime_backend import (
    ONNXRuntimeBackend
)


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



def test_model_exists(toy_model):

    assert os.path.isfile(
        toy_model
    )


def test_onnxruntime_load(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )

    inputs = backend.get_inputs()

    outputs = backend.get_outputs()


    assert len(inputs)>0

    assert len(outputs)>0



def test_input_information(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )

    info = backend.get_inputs()[0]


    assert info["name"]=="input"


    assert info["shape"] == [
        1,
        3,
        224,
        224
    ]


def test_output_information(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )

    info = backend.get_outputs()[0]


    assert info["name"] == "output"


    assert info["shape"] == [
        1,
        3,
        224,
        224
    ]



def test_cpu_inference(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )

    result = backend.inference()


    assert result["status"] == "PASS"



def test_output_finite(toy_model):

    backend = ONNXRuntimeBackend(
        toy_model
    )

    result = backend.inference()


    assert (
        result["output_check"]["status"]
        ==
        "PASS"
    )

    # ==========================
    # check_onnx failure tests
    # ==========================
def test_invalid_onnx_file_fail(tmp_path):

    bad_model = tmp_path / "bad.onnx"

    # 创建损坏模型文件
    bad_model.write_bytes(
        b"not an onnx model"
    )


    report = tmp_path / "report.json"


    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",

            "--model",
            str(bad_model),

            "--spec",
            "model_spec.yaml",

            "--artifact-kind",
            "toy",

            "--report",
            str(report)
        ],

        capture_output=True,

        text=True
    )


    # 必须失败
    assert result.returncode != 0

def test_sha256_mismatch_fail(tmp_path):

    from tests.fixtures.toy_onnx_factory import (
        create_toy_onnx
    )

    import yaml


    model = tmp_path / "toy.onnx"

    create_toy_onnx(
        str(model)
    )


    spec = tmp_path / "spec.yaml"


    spec.write_text(
        """
artifact_path: toy.onnx

sha256: wrong_hash


inputs:

  - name: input
    shape:
      - 1
      - 3
      - 224
      - 224
    dtype: float32


outputs:

  - name: output
    shape:
      - 1
      - 3
      - 224
      - 224
    dtype: float32
""",
        encoding="utf-8"
    )


    report = tmp_path / "report.json"


    result = subprocess.run(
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
            str(report)
        ],

        capture_output=True,

        text=True
    )


    assert result.returncode != 0
    # formal缺少SHA必须失败
def test_formal_without_sha256_fail(tmp_path):

    from tests.fixtures.toy_onnx_factory import (
        create_toy_onnx
    )

    model = tmp_path / "toy.onnx"

    create_toy_onnx(
        str(model)
    )


    spec = tmp_path / "spec.yaml"


    spec.write_text(
        """
artifact_path: toy.onnx

sha256:


inputs:

  - name: input
    shape:
      - 1
      - 3
      - 224
      - 224
    dtype: float32


outputs:

  - name: output
    shape:
      - 1
      - 3
      - 224
      - 224
    dtype: float32
""",
        encoding="utf-8"
    )


    report = tmp_path / "report.json"


    result = subprocess.run(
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
            str(report)
        ],

        capture_output=True,

        text=True
    )


    assert result.returncode != 0
    # toy缺少SHA允许通过
def test_toy_without_sha256_allowed(tmp_path):

    from tests.fixtures.toy_onnx_factory import (
        create_toy_onnx
    )

    import json


    model = tmp_path / "toy.onnx"

    create_toy_onnx(
        str(model)
    )


    spec = tmp_path / "spec.yaml"


    spec.write_text(
        """
artifact_path: toy.onnx

sha256:


inputs:

- name: input
  shape:
  - 1
  - 3
  - 224
  - 224
  dtype: float32


outputs:

- name: output
  shape:
  - 1
  - 3
  - 224
  - 224
  dtype: float32
""",
        encoding="utf-8"
    )


    report = tmp_path / "report.json"


    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deployment.check_onnx",

            "--model",
            str(model),

            "--spec",
            str(spec),

            "--artifact-kind",
            "toy",

            "--report",
            str(report)
        ],

        capture_output=True,

        text=True
    )


    assert result.returncode == 0


    data = json.loads(
        report.read_text(
            encoding="utf-8"
        )
    )


    assert data["artifact_kind"] == "toy"


    assert (
        "actual_sha256"
        in
        data["sha256_check"]
    )


    assert (
        data["sha256_check"]["warning"]
        ==
        "sha256_not_provided"
    )
def test_invalid_onnx_checker_fail(
    tmp_path
):

    bad_model = tmp_path / "bad.onnx"


    bad_model.write_bytes(
        b"invalid onnx"
    )


    report = tmp_path / "report.json"


    result = subprocess.run(
        [
            sys.executable,

            "-m",

            "deployment.check_onnx",

            "--model",

            str(bad_model),

            "--spec",

            "model_spec.yaml",

            "--artifact-kind",

            "toy",

            "--report",

            str(report)
        ],

        capture_output=True,

        text=True
    )


    assert result.returncode != 0