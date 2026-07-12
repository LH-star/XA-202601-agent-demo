from pathlib import Path

import pytest

from common.errors import ConfigError
from pipeline.model_registry import load_model_registry


ROOT = Path(__file__).resolve().parents[1]


def test_example_model_registry_is_loadable():
    registry = load_model_registry(ROOT / "configs/model_registry.example.yaml")

    assert registry.registry_version == "1.0"
    assert registry.get("det_ir_v1").module == "detection"
    assert registry.get("det_ir_v1").artifact_path == Path(
        "artifacts/models/detection/det_ir_v1/model.pt"
    )


def test_model_registry_rejects_absolute_artifact_path(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        """registry_version: '1.0'\nmodels:\n  - model_id: det_ir_v1\n    owner: student_4\n    module: detection\n    backend: pytorch\n    artifact_path: C:/weights/model.pt\n    dataset_version: raw_v1\n""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="relative"):
        load_model_registry(path)


def test_model_registry_rejects_duplicate_model_id(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        """registry_version: '1.0'\nmodels:\n  - &model\n    model_id: det_ir_v1\n    owner: student_4\n    module: detection\n    backend: pytorch\n    artifact_path: artifacts/models/detection/det_ir_v1/model.pt\n    dataset_version: raw_v1\n  - *model\n""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="duplicate"):
        load_model_registry(path)


def test_model_registry_rejects_invalid_sha256(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        """registry_version: '1.0'\nmodels:\n  - model_id: det_ir_v1\n    owner: student_4\n    module: detection\n    backend: pytorch\n    artifact_path: artifacts/models/detection/det_ir_v1/model.pt\n    sha256: not-a-digest\n    dataset_version: raw_v1\n""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="sha256"):
        load_model_registry(path)
