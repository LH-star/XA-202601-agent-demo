"""Formal scene experiment configuration tests."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write_config_copy(tmp_path: Path, **overrides: object) -> Path:
    source = REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    raw.update(overrides)
    target = tmp_path / "scene_v1.yaml"
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return target


def test_formal_scene_config_accepts_canonical_values() -> None:
    from scene_understanding.experiment import load_scene_config

    config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")

    assert config.model_id == "scene_v1"
    assert config.seed == 20260705
    assert config.input_size == (224, 224)
    assert config.classes == ("air", "sea", "urban", "forest")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("seed", 7, "seed"),
        ("input_size", [256, 256], "input_size"),
        ("manifest_path", "docs/not_the_scene_manifest.csv", "manifest_path"),
        ("classes", ["air", "sea", "urban", "other"], "classes"),
    ],
)
def test_formal_scene_config_rejects_frozen_contract_drift(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    from scene_understanding.experiment import SceneExperimentError, load_scene_config

    config_path = _write_config_copy(tmp_path, **{field: value})

    with pytest.raises(SceneExperimentError, match=message):
        load_scene_config(config_path)


def test_formal_scene_manifest_matches_the_frozen_split() -> None:
    from scene_understanding.experiment import load_scene_config, validate_scene_manifest

    config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")

    assert validate_scene_manifest(config) == {"train": 540, "val": 104, "test": 106}


def test_formal_scene_loaders_keep_test_out_of_training() -> None:
    from scene_understanding.experiment import load_scene_config
    from scene_understanding.train import build_formal_scene_loaders

    config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")
    train_loader, val_loader = build_formal_scene_loaders(config)

    assert len(train_loader.dataset) == 540
    assert len(val_loader.dataset) == 104
    assert train_loader.dataset.dataset is not val_loader.dataset.dataset


def test_formal_scene_training_rejects_existing_weight_without_overwrite(tmp_path: Path) -> None:
    from scene_understanding.experiment import SceneExperimentError, load_scene_config
    from scene_understanding.train import train_formal_scene

    base_config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")
    config = replace(base_config, output_root=tmp_path / "scene_v1")
    config.output_root.mkdir()
    config.weight_path.write_bytes(b"existing formal model")

    with pytest.raises(SceneExperimentError, match="already exists"):
        train_formal_scene(config)


def test_scene_evaluation_preprocessing_has_the_formal_tensor_contract() -> None:
    from scene_understanding.preprocessing import build_scene_evaluation_transform

    image = Image.fromarray(np.full((64, 96, 3), 127, dtype=np.uint8), mode="RGB")
    tensor = build_scene_evaluation_transform()(image)

    assert tuple(tensor.shape) == (1, 224, 224)
    assert tensor.dtype == torch.float32
    assert bool(tensor.isfinite().all())


def test_formal_scene_evaluation_requires_the_canonical_weight(tmp_path: Path) -> None:
    from scene_understanding.evaluate import evaluate_formal_scene
    from scene_understanding.experiment import SceneExperimentError, load_scene_config

    base_config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")
    config = replace(base_config, output_root=tmp_path / "scene_v1")

    with pytest.raises(SceneExperimentError, match="weight does not exist"):
        evaluate_formal_scene(config)


def test_formal_scene_onnx_handoff_uses_a_pytorch_reference(tmp_path: Path) -> None:
    from scene_understanding.experiment import load_scene_config
    from scene_understanding.export_onnx import export_formal_scene_onnx
    from scene_understanding.model import build_scene_model

    base_config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")
    config = replace(base_config, output_root=tmp_path / "scene_v1")
    config.output_root.mkdir()
    torch.save(build_scene_model().state_dict(), config.weight_path)

    result = export_formal_scene_onnx(config)
    spec = yaml.safe_load(config.model_spec_path.read_text(encoding="utf-8"))

    assert result == config.onnx_path
    assert config.reference_input_path.is_file()
    assert config.reference_output_path.is_file()
    assert spec["runtime_check"]["reference_backend"] == "pytorch"
    assert spec["inputs"] == [{"name": "input", "shape": [1, 1, 224, 224], "dtype": "float32"}]
    assert spec["outputs"] == [{"name": "output", "shape": [1, 4], "dtype": "float32"}]


def test_formal_scene_provenance_is_standard_json() -> None:
    from scene_understanding.experiment import load_scene_config, scene_provenance

    config = load_scene_config(REPOSITORY_ROOT / "scene_understanding" / "configs" / "scene_v1.yaml")
    provenance = scene_provenance(config)

    assert set(provenance) == {
        "config_sha256",
        "scene_manifest_sha256",
        "base_split_manifest_sha256",
        "environment",
    }
    assert all(isinstance(value, str) and value for value in provenance["environment"].values())
    json.dumps(provenance, allow_nan=False)
