from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_sensor_config_freezes_the_canonical_base_split_and_binary_classes() -> None:
    from scene_understanding.sensor_experiment import load_sensor_config

    config = load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")

    assert config.model_id == "sensor_v1"
    assert config.classes == ("IR", "SAR")
    assert config.expected_split_counts == {"train": 540, "val": 104, "test": 106}
    assert config.input_size == (224, 224)
    assert config.onnx_opset == 17


def test_sensor_config_uses_a_canonical_test_metrics_path() -> None:
    from scene_understanding.sensor_experiment import load_sensor_config

    config = load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")

    assert config.metrics_path == config.output_root / "metrics_test.json"


def test_sensor_loaders_exclude_test_and_target_sensor_type() -> None:
    from scene_understanding.sensor_experiment import load_sensor_config, validate_sensor_manifest
    from scene_understanding.train_sensor import build_formal_sensor_loaders

    config = load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")
    train_loader, val_loader = build_formal_sensor_loaders(config)

    assert validate_sensor_manifest(config) == {"train": 540, "val": 104, "test": 106}
    assert len(train_loader.dataset) == 540
    assert len(val_loader.dataset) == 104
    assert set(train_loader.dataset.dataset.class_to_index) == {"IR", "SAR"}


def test_sensor_onnx_handoff_is_static_binary_grayscale(tmp_path: Path) -> None:
    from scene_understanding.export_sensor_onnx import export_formal_sensor_onnx
    from scene_understanding.sensor_experiment import load_sensor_config
    from scene_understanding.sensor_model import build_sensor_model

    base_config = load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")
    config = replace(base_config, output_root=tmp_path / "sensor_v1")
    config.output_root.mkdir()
    torch.save(build_sensor_model().state_dict(), config.weight_path)

    result = export_formal_sensor_onnx(config)
    spec = yaml.safe_load(config.model_spec_path.read_text(encoding="utf-8"))

    assert result == config.onnx_path
    assert spec["role"] == "sensor_resolution"
    assert spec["inputs"] == [{"name": "input", "shape": [1, 1, 224, 224], "dtype": "float32"}]
    assert spec["outputs"] == [{"name": "output", "shape": [1, 2], "dtype": "float32"}]
    assert spec["postprocess"] == {"type": "argmax_softmax", "classes": ["IR", "SAR"]}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_id", "sensor_v2", "model_id"),
        ("classes", ["SAR", "IR"], "classes"),
        ("manifest_path", "docs/other.csv", "manifest_path"),
        ("device", "cuda", "device"),
    ],
)
def test_sensor_config_rejects_contract_drift(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    from scene_understanding.sensor_experiment import SensorExperimentError, load_sensor_config

    raw = yaml.safe_load((ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    raw[field] = value
    config_path = tmp_path / "sensor_v1.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(SensorExperimentError, match=message):
        load_sensor_config(config_path)
