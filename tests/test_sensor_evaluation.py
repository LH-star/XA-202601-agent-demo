from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn
import yaml


ROOT = Path(__file__).resolve().parents[1]


class FixedLogitModel(nn.Module):
    def __init__(self, logits: list[list[float]]) -> None:
        super().__init__()
        self._logits = torch.tensor(logits, dtype=torch.float32)
        self._offset = 0

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        end = self._offset + images.shape[0]
        output = self._logits[self._offset:end]
        self._offset = end
        return output

    def load_state_dict(self, state_dict: object, strict: bool = True):  # type: ignore[override]
        return torch.nn.modules.module._IncompatibleKeys([], [])


def _temporary_config(tmp_path: Path):
    from scene_understanding.sensor_experiment import load_sensor_config

    base = load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")
    output_root = tmp_path / "sensor_v1"
    output_root.mkdir()
    return replace(base, output_root=output_root)


def _write_weight_and_spec(config, *, weight: bytes = b"frozen sensor checkpoint") -> None:
    config.weight_path.write_bytes(weight)
    spec = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "postprocess": {"classes": ["IR", "SAR"]},
        "pytorch_weight_sha256": hashlib.sha256(weight).hexdigest(),
    }
    config.model_spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")


def _two_sample_loader() -> list[dict[str, torch.Tensor]]:
    return [
        {
            "image": torch.zeros((2, 1, 224, 224), dtype=torch.float32),
            "target": torch.tensor([0, 1], dtype=torch.int64),
        }
    ]


def test_formal_sensor_loader_uses_exactly_the_canonical_test_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scene_understanding.evaluate_sensor as evaluate_sensor
    from scene_understanding.sensor_experiment import load_sensor_config

    config = load_sensor_config(ROOT / "scene_understanding" / "configs" / "sensor_v1.yaml")
    validated: list[object] = []
    monkeypatch.setattr(
        evaluate_sensor,
        "validate_sensor_manifest",
        lambda received_config: validated.append(received_config),
    )
    loader = evaluate_sensor.build_formal_sensor_test_loader(config)
    subset = loader.dataset
    dataset = subset.dataset

    assert validated == [config]
    assert len(subset) == 106
    assert dataset.classification_target_column == "sensor_type"
    assert dataset.class_to_index == {"IR": 0, "SAR": 1}
    assert all(dataset.rows[index]["split"] == "test" for index in subset.indices)


def test_formal_sensor_evaluation_writes_binary_metrics_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scene_understanding.evaluate_sensor as evaluate_sensor

    config = _temporary_config(tmp_path)
    _write_weight_and_spec(config)
    model = FixedLogitModel([[6.0, 0.0], [0.1, 0.2]])
    monkeypatch.setattr(evaluate_sensor, "build_formal_sensor_test_loader", lambda _config: _two_sample_loader())
    monkeypatch.setattr(evaluate_sensor, "build_sensor_model", lambda: model)
    monkeypatch.setattr(evaluate_sensor, "load_scene_weights", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(evaluate_sensor, "sensor_provenance", lambda _config: {"source": "test"})

    report = evaluate_sensor.evaluate_formal_sensor(config)
    saved = json.loads(config.metrics_path.read_text(encoding="utf-8"))

    assert report == saved
    assert report["status"] == "formal_tested"
    assert report["split"] == "test"
    assert report["test_samples"] == 2
    assert report["classes"] == ["IR", "SAR"]
    assert report["metrics"] == {"accuracy": 1.0}
    assert report["confusion_matrix"] == [[1, 0], [0, 1]]
    assert report["per_class_recall"] == {"IR": 1.0, "SAR": 1.0}
    assert report["low_confidence"] == {"threshold": 0.75, "count": 1, "rate": 0.5}
    assert report["provenance"] == {"source": "test"}


def test_formal_sensor_evaluation_refuses_to_replace_existing_metrics_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scene_understanding.evaluate_sensor as evaluate_sensor
    from scene_understanding.sensor_experiment import SensorExperimentError

    config = _temporary_config(tmp_path)
    _write_weight_and_spec(config)
    config.metrics_path.write_text('{"status": "previous"}\n', encoding="utf-8")
    model = FixedLogitModel([[6.0, 0.0], [0.1, 0.2]])
    monkeypatch.setattr(evaluate_sensor, "build_formal_sensor_test_loader", lambda _config: _two_sample_loader())
    monkeypatch.setattr(evaluate_sensor, "build_sensor_model", lambda: model)
    monkeypatch.setattr(evaluate_sensor, "load_scene_weights", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(evaluate_sensor, "sensor_provenance", lambda _config: {"source": "test"})

    with pytest.raises(SensorExperimentError, match="metrics already exist"):
        evaluate_sensor.evaluate_formal_sensor(config)

    assert json.loads(config.metrics_path.read_text(encoding="utf-8")) == {"status": "previous"}


def test_formal_sensor_evaluation_overwrite_replaces_existing_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scene_understanding.evaluate_sensor as evaluate_sensor

    config = _temporary_config(tmp_path)
    _write_weight_and_spec(config)
    config.metrics_path.write_text('{"status": "previous"}\n', encoding="utf-8")
    model = FixedLogitModel([[6.0, 0.0], [0.1, 0.2]])
    monkeypatch.setattr(evaluate_sensor, "build_formal_sensor_test_loader", lambda _config: _two_sample_loader())
    monkeypatch.setattr(evaluate_sensor, "build_sensor_model", lambda: model)
    monkeypatch.setattr(evaluate_sensor, "load_scene_weights", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(evaluate_sensor, "sensor_provenance", lambda _config: {"source": "test"})

    report = evaluate_sensor.evaluate_formal_sensor(config, overwrite=True)

    assert json.loads(config.metrics_path.read_text(encoding="utf-8")) == report
    assert report["status"] == "formal_tested"


def test_formal_sensor_evaluation_rejects_model_spec_hash_mismatch(tmp_path: Path) -> None:
    from scene_understanding.evaluate_sensor import evaluate_formal_sensor
    from scene_understanding.sensor_experiment import SensorExperimentError

    config = _temporary_config(tmp_path)
    _write_weight_and_spec(config)
    spec = yaml.safe_load(config.model_spec_path.read_text(encoding="utf-8"))
    spec["pytorch_weight_sha256"] = "0" * 64
    config.model_spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")

    with pytest.raises(SensorExperimentError, match="sha256"):
        evaluate_formal_sensor(config)


def test_formal_sensor_evaluation_rejects_nonfinite_logits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scene_understanding.evaluate_sensor as evaluate_sensor
    from scene_understanding.sensor_experiment import SensorExperimentError

    config = _temporary_config(tmp_path)
    _write_weight_and_spec(config)
    monkeypatch.setattr(evaluate_sensor, "build_formal_sensor_test_loader", lambda _config: _two_sample_loader())
    monkeypatch.setattr(evaluate_sensor, "build_sensor_model", lambda: FixedLogitModel([[float("nan"), 0.0], [0.0, 1.0]]))
    monkeypatch.setattr(evaluate_sensor, "load_scene_weights", lambda *_args, **_kwargs: {})

    with pytest.raises(SensorExperimentError, match="non-finite"):
        evaluate_sensor.evaluate_formal_sensor(config)
