from pathlib import Path
from typing import Any
import json
import math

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


def structured_path_with_component(field: str, component: str) -> str:
    if field == "artifact_path":
        return f"artifacts/models/{component}/model.pt"
    if field == "config_path":
        return f"detection/{component}/config.yaml"
    if field == "metrics_path":
        return f"docs/{component}/metrics.json"
    raise AssertionError(f"unexpected structured path field: {field}")


def test_example_model_registry_is_loadable():
    registry = load_model_registry(ROOT / "configs/model_registry.example.yaml")
    model = registry.get("det_ir_v1")
    decision_model = registry.get("decision_v1")

    assert registry.registry_version == "1.0"
    assert model.module == "detection"
    assert model.artifact_path == Path(
        "artifacts/models/detection/det_ir_v1/model.pt"
    )
    assert model.version == "1.0.0"
    assert model.reproduce_command
    assert "python" in model.reproduce_command
    assert decision_model.module == "decision"
    assert decision_model.owner == "student_3"
    assert decision_model.artifact_path == Path(
        "artifacts/models/decision/decision_v1/model.pt"
    )
    assert {
        artifact.dataset_version for artifact in registry.models.values()
    } == {"base_split_v1"}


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


def test_model_registry_wraps_invalid_utf8_with_path_and_cause(tmp_path: Path):
    path = tmp_path / "invalid-utf8.yaml"
    path.write_bytes(b"\xff")

    with pytest.raises(ConfigError) as exc_info:
        load_model_registry(path)

    assert str(path) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


def test_model_registry_keeps_read_oserror_in_config_error_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    path = tmp_path / "unreadable.yaml"
    path.write_text("registry_version: '1.0'\nmodels: []\n", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_for_registry(candidate: Path, *args, **kwargs):
        if candidate == path:
            raise PermissionError("registry access denied")
        return original_read_text(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_for_registry)

    with pytest.raises(ConfigError) as exc_info:
        load_model_registry(path)

    assert str(path) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, PermissionError)


def test_model_registry_keeps_yaml_errors_in_config_error_boundary(tmp_path: Path):
    path = tmp_path / "malformed.yaml"
    path.write_text("models: [\n", encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        load_model_registry(path)

    assert str(path) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, yaml.YAMLError)


def test_model_registry_does_not_wrap_programming_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    path = tmp_path / "models.yaml"
    path.write_text("registry_version: '1.0'\nmodels: []\n", encoding="utf-8")

    def fail_with_programming_error(candidate: Path, *args, **kwargs):
        raise RuntimeError("unexpected registry bug")

    monkeypatch.setattr(Path, "read_text", fail_with_programming_error)

    with pytest.raises(RuntimeError, match="unexpected registry bug"):
        load_model_registry(path)


@pytest.mark.parametrize("field", ["artifact_path", "config_path", "metrics_path"])
@pytest.mark.parametrize(
    "value",
    [
        "/private/model.pt",
        "C:/private/model.pt",
        r"C:\private\cfg.yaml",
        r"C:relative\model.pt",
        "C:relative/model.pt",
        r"\\server\share\model.pt",
        "//server/share/model.pt",
        "../secret.json",
        "configs/../secret.json",
        r"..\secret.json",
        r"artifacts\models\detection\model.pt",
    ],
)
def test_model_registry_rejects_nonportable_paths(
    tmp_path: Path,
    field: str,
    value: str,
):
    values = valid_model_values()
    values[field] = value
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError):
        load_model_registry(path)


@pytest.mark.parametrize("field", ["artifact_path", "config_path", "metrics_path"])
@pytest.mark.parametrize(
    "component",
    [
        "CON",
        "prn.txt",
        "AuX.yaml",
        "nul.json",
        *(f"COM{index}.bin" for index in range(1, 10)),
        *(f"lpt{index}.log" for index in range(1, 10)),
    ],
)
def test_model_registry_rejects_windows_reserved_path_components(
    tmp_path: Path,
    field: str,
    component: str,
):
    values = valid_model_values()
    values[field] = structured_path_with_component(field, component)
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match=field):
        load_model_registry(path)


@pytest.mark.parametrize("field", ["artifact_path", "config_path", "metrics_path"])
@pytest.mark.parametrize(
    "component",
    [
        "bad<name",
        "bad>name",
        'bad"name',
        "bad|name",
        "bad?name",
        "bad*name",
        "bad:name",
        "trailing.",
        "trailing ",
        "control\x01name",
        "delete\x7fname",
    ],
)
def test_model_registry_rejects_windows_invalid_path_components(
    tmp_path: Path,
    field: str,
    component: str,
):
    values = valid_model_values()
    values[field] = structured_path_with_component(field, component)
    path = write_registry(tmp_path, [values])

    with pytest.raises(ConfigError, match=field):
        load_model_registry(path)


def test_model_registry_accepts_portable_posix_relative_paths(tmp_path: Path):
    values = valid_model_values()
    values["config_path"] = "detection/configs/det_ir_v1.yaml"
    values["metrics_path"] = "docs/metrics/det_ir_v1.json"
    path = write_registry(tmp_path, [values])

    model = load_model_registry(path).get("det_ir_v1")

    assert model.artifact_path == Path(
        "artifacts/models/detection/det_ir_v1/model.pt"
    )
    assert model.config_path == Path("detection/configs/det_ir_v1.yaml")
    assert model.metrics_path == Path("docs/metrics/det_ir_v1.json")


@pytest.mark.parametrize("component", ["com10", "lpt10.txt", "auxiliary", ".hidden", "模型版本"])
def test_model_registry_accepts_legal_cross_platform_components(
    tmp_path: Path,
    component: str,
):
    values = valid_model_values()
    values["artifact_path"] = structured_path_with_component("artifact_path", component)
    values["config_path"] = structured_path_with_component("config_path", component)
    values["metrics_path"] = structured_path_with_component("metrics_path", component)
    path = write_registry(tmp_path, [values])

    model = load_model_registry(path).get("det_ir_v1")

    assert component in model.artifact_path.parts
    assert component in model.config_path.parts
    assert component in model.metrics_path.parts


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


def test_production_registry_tracks_formal_detector_resources():
    registry = load_model_registry(ROOT / "configs" / "model_registry.yaml")

    for model_id, detector_id in (("det_ir_v1", "det_ir"), ("det_sar_v1", "det_sar")):
        resource = registry.get(model_id)

        assert resource.owner == "student_4"
        assert resource.module == "detection"
        assert resource.backend == "pytorch"
        assert resource.artifact_path == Path(
            f"artifacts/models/detection/{model_id}/model.pt"
        )
        assert resource.input_size == (640, 640)
        assert resource.dataset_version == "base_split_v1"
        assert resource.config_path == Path(f"detection/configs/{model_id}.yaml")
        assert resource.metrics_path == Path(f"docs/metrics/{model_id}.json")
        assert resource.sha256 is not None
        assert detector_id in resource.reproduce_command

        metrics_path = ROOT / resource.metrics_path
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert report["model_id"] == model_id
        assert report["detector_id"] == detector_id
        assert report["split"] == "test"
        assert report["weight_sha256"] == resource.sha256
        assert math.isfinite(report["metrics"]["map50"])


def test_production_registry_tracks_the_formal_scene_resource():
    registry = load_model_registry(ROOT / "configs" / "model_registry.yaml")
    resource = registry.get("scene_v1")

    assert resource.owner == "student_3"
    assert resource.module == "scene"
    assert resource.backend == "pytorch"
    assert resource.artifact_path == Path("artifacts/models/scene/scene_v1/model.pth")
    assert resource.input_size == (224, 224)
    assert resource.dataset_version == "base_split_v1"
    assert resource.config_path == Path("scene_understanding/configs/scene_v1.yaml")
    assert resource.metrics_path == Path("docs/metrics/scene_v1.json")
    assert resource.sha256 is not None

    report = json.loads((ROOT / resource.metrics_path).read_text(encoding="utf-8"))
    assert report["model_id"] == "scene_v1"
    assert report["split"] == "test"
    assert report["weight_sha256"] == resource.sha256
    assert math.isfinite(report["metrics"]["accuracy"])
    assert math.isfinite(report["metrics"]["macro_f1"])
    assert report["onnx_cpu_alignment"]["reference_backend"] == "pytorch"


@pytest.mark.parametrize(
    ("model_id", "expected_module", "expected_path", "metric_key"),
    [
        (
            "scene_v1_onnx",
            "scene",
            "artifacts/models/scene/scene_v1/scene_v1.onnx",
            "scene_v1",
        ),
        (
            "decision_v1_onnx",
            "decision",
            "artifacts/models/decision/decision_v1/decision_v1.onnx",
            "decision_v1",
        ),
        (
            "det_ir_v1_onnx",
            "detection",
            "artifacts/models/detection/det_ir_v1/model.onnx",
            "det_ir_v1",
        ),
        (
            "det_sar_v1_onnx",
            "detection",
            "artifacts/models/detection/det_sar_v1/model.onnx",
            "det_sar_v1",
        ),
        (
            "det_ir_opt_v1_onnx",
            "detection",
            "artifacts/models/detection/det_ir_opt_v1/model.onnx",
            "det_ir_opt_v1",
        ),
        (
            "det_sar_opt_v1_onnx",
            "detection",
            "artifacts/models/detection/det_sar_opt_v1/model.onnx",
            "det_sar_opt_v1",
        ),
    ],
)
def test_production_registry_tracks_hybrid_onnx_resources(
    model_id: str,
    expected_module: str,
    expected_path: str,
    metric_key: str,
) -> None:
    registry = load_model_registry(ROOT / "configs" / "model_registry.yaml")
    resource = registry.get(model_id)

    assert resource.owner == "student_6"
    assert resource.module == expected_module
    assert resource.backend == "onnxruntime_cpu"
    assert resource.artifact_path == Path(expected_path)
    assert resource.dataset_version == "base_split_v1"
    assert resource.sha256 is not None
    report = json.loads((ROOT / resource.metrics_path).read_text(encoding="utf-8"))
    assert report["model_id"] == metric_key
    assert report["onnx_cpu_alignment"]["onnx_sha256"] == resource.sha256


def test_production_registry_tracks_the_formal_decision_resource():
    registry = load_model_registry(ROOT / "configs" / "model_registry.yaml")
    resource = registry.get("decision_v1")

    assert resource.owner == "student_3"
    assert resource.module == "decision"
    assert resource.backend == "pytorch"
    assert resource.artifact_path == Path("artifacts/models/decision/decision_v1/model.pth")
    assert resource.dataset_version == "base_split_v1"
    assert resource.config_path == Path("decision/configs/decision_v1.yaml")
    assert resource.metrics_path == Path("docs/metrics/decision_v1.json")
    assert resource.sha256 is not None

    report = json.loads((ROOT / resource.metrics_path).read_text(encoding="utf-8"))
    assert report["model_id"] == "decision_v1"
    assert report["split"] == "val"
    assert report["weight_sha256"] == resource.sha256
    assert math.isfinite(report["metrics"]["routing_accuracy"])
    assert report["onnx_cpu_alignment"]["reference_backend"] == "pytorch"
    assert "does not claim a detector mAP improvement" in report["limitations"]
