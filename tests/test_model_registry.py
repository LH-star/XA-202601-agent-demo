from pathlib import Path
from typing import Any

import pytest
import yaml

from common.errors import ConfigError
from pipeline.model_registry import load_model_registry


ROOT = Path(__file__).resolve().parents[1]


def valid_model_values() -> dict[str, Any]:
    return {
        "model_id": "det_ir_v1",
        "version": "1.0.0",
        "owner": "student_4",
        "module": "detection",
        "backend": "pytorch",
        "artifact_path": "artifacts/models/detection/det_ir_v1/model.pt",
        "dataset_version": "raw_v1",
        "reproduce_command": (
            "python -m tools.run_pipeline_v1 --image data/sample.png --class-count 4"
        ),
    }


def write_registry(tmp_path: Path, models: list[dict[str, Any]]) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(
            {"registry_version": "1.0", "models": models},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def test_example_model_registry_is_loadable():
    registry = load_model_registry(ROOT / "configs/model_registry.example.yaml")
    model = registry.get("det_ir_v1")

    assert registry.registry_version == "1.0"
    assert model.module == "detection"
    assert model.artifact_path == Path(
        "artifacts/models/detection/det_ir_v1/model.pt"
    )
    assert model.version == "1.0.0"
    assert model.reproduce_command
    assert "python" in model.reproduce_command


@pytest.mark.parametrize("missing", ["version", "reproduce_command"])
def test_model_registry_requires_traceability_fields(tmp_path: Path, missing: str):
    values = valid_model_values()
    values.pop(missing)
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match=missing):
        load_model_registry(path)


@pytest.mark.parametrize("field", ["version", "reproduce_command"])
@pytest.mark.parametrize("value", ["", "   "])
def test_model_registry_rejects_blank_traceability_fields(
    tmp_path: Path, field: str, value: str
):
    values = valid_model_values()
    values[field] = value
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match=field):
        load_model_registry(path)


def test_model_registry_rejects_unknown_fields(tmp_path: Path):
    values = valid_model_values()
    values["verison"] = "typo"
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match="unknown model fields.*verison"):
        load_model_registry(path)


def test_model_registry_rejects_non_string_field_names_before_unknown_fields(
    tmp_path: Path,
):
    values: dict[Any, Any] = valid_model_values()
    values[1] = "invalid"
    values["verison"] = "typo"
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError) as exc_info:
        load_model_registry(path)

    assert str(exc_info.value) == "model field names must be strings: ['1 (int)']"


def test_model_registry_rejects_absolute_artifact_path(tmp_path: Path):
    values = valid_model_values()
    values["artifact_path"] = "C:/weights/model.pt"
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match="relative"):
        load_model_registry(path)


def test_model_registry_rejects_duplicate_model_id(tmp_path: Path):
    values = valid_model_values()
    path = write_registry(tmp_path, [values, dict(values)])

    with pytest.raises(ConfigError, match="duplicate"):
        load_model_registry(path)


def test_model_registry_rejects_invalid_sha256(tmp_path: Path):
    values = valid_model_values()
    values["sha256"] = "not-a-digest"
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match="sha256"):
        load_model_registry(path)


def test_model_registry_rejects_invalid_input_size(tmp_path: Path):
    values = valid_model_values()
    values["input_size"] = [640, 0]
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match="input_size"):
        load_model_registry(path)
