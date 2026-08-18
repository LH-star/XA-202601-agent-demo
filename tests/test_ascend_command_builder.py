from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml


def _write_spec(tmp_path: Path, **overrides: object) -> Path:
    payload: dict[str, object] = {
        "spec_version": "1.0",
        "model_id": "det_ir_v1",
        "registry_model_id": "det_ir_v1_onnx",
        "model_version": "1.0.0",
        "artifact_path": "artifacts/models/detection/det_ir_v1/model.onnx",
        "sha256": "0" * 64,
        "opset_version": 13,
        "inputs": [
            {
                "name": "images",
                "shape": [1, 3, 640, 640],
                "dtype": "float32",
            }
        ],
        "outputs": [
            {
                "name": "output0",
                "shape": [1, 8, 8400],
                "dtype": "float32",
            }
        ],
        "atc": {"input_format": "NCHW", "framework": 5},
    }
    payload.update(overrides)
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_build_atc_command_uses_frozen_spec_and_explicit_soc(tmp_path: Path) -> None:
    from deployment.ascend.convert_atc import build_atc_command, load_deployment_spec

    spec = load_deployment_spec(_write_spec(tmp_path))

    command = build_atc_command(
        spec,
        soc_version="Ascend310B1",
        output_prefix=Path("artifacts/models/deployment/det_ir_v1/model"),
    )

    assert command == [
        "atc",
        "--model=artifacts/models/detection/det_ir_v1/model.onnx",
        "--framework=5",
        "--output=artifacts/models/deployment/det_ir_v1/model",
        "--input_format=NCHW",
        "--input_shape=images:1,3,640,640",
        "--soc_version=Ascend310B1",
    ]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"inputs": [{"name": "images", "shape": [1, 3, -1, 640], "dtype": "float32"}]}, "fixed positive"),
        ({"artifact_path": "../model.onnx"}, "repository-relative"),
        ({"atc": {"input_format": "NCHW", "framework": 3}}, "framework"),
        ({"spec_version": "2.0"}, "spec_version"),
        ({"outputs": [
            {"name": "output0", "shape": [1, 8, 8400], "dtype": "float32"},
            {"name": "output1", "shape": [1, 4], "dtype": "float32"},
        ]}, "exactly one output"),
    ],
)
def test_deployment_spec_rejects_unsafe_or_unsupported_values(
    tmp_path: Path,
    overrides: dict[str, object],
    message: str,
) -> None:
    from deployment.ascend.convert_atc import DeploymentSpecError, load_deployment_spec

    with pytest.raises(DeploymentSpecError, match=message):
        load_deployment_spec(_write_spec(tmp_path, **overrides))


def test_build_atc_command_rejects_invalid_soc_version(tmp_path: Path) -> None:
    from deployment.ascend.convert_atc import (
        DeploymentSpecError,
        build_atc_command,
        load_deployment_spec,
    )

    spec = load_deployment_spec(_write_spec(tmp_path))

    with pytest.raises(DeploymentSpecError, match="soc_version"):
        build_atc_command(
            spec,
            soc_version="Ascend310B1;rm",
            output_prefix=Path("artifacts/models/deployment/det_ir_v1/model"),
        )


def test_validate_model_artifact_checks_file_and_sha256(tmp_path: Path) -> None:
    from deployment.ascend.convert_atc import (
        DeploymentSpecError,
        load_deployment_spec,
        validate_model_artifact,
    )

    model = tmp_path / "artifacts" / "models" / "detection" / "det_ir_v1" / "model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"formal-onnx")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    spec = load_deployment_spec(_write_spec(tmp_path, sha256=digest))

    assert validate_model_artifact(spec, repository_root=tmp_path) == digest

    model.write_bytes(b"changed")
    with pytest.raises(DeploymentSpecError, match="sha256 mismatch"):
        validate_model_artifact(spec, repository_root=tmp_path)


def test_validate_model_artifact_rejects_missing_file(tmp_path: Path) -> None:
    from deployment.ascend.convert_atc import (
        DeploymentSpecError,
        load_deployment_spec,
        validate_model_artifact,
    )

    spec = load_deployment_spec(_write_spec(tmp_path))

    with pytest.raises(DeploymentSpecError, match="model file does not exist"):
        validate_model_artifact(spec, repository_root=tmp_path)
