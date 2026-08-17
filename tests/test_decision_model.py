"""Unit tests for the learned decision-model boundary."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

from common.contracts import QualityLevel, QualityResult, SceneLabel, SceneResult, SensorType


def _scene(*, sensor_type: SensorType = SensorType.IR) -> SceneResult:
    return SceneResult(
        frame_id="frame_001",
        trace_id="trace_001",
        scene_label=SceneLabel.SEA,
        sensor_type=sensor_type,
        scene_confidence=0.9,
        model_version="scene_v1",
    )


def _quality() -> QualityResult:
    return QualityResult(
        frame_id="frame_001",
        trace_id="trace_001",
        blur_score=0.8,
        contrast_score=0.4,
        noise_score=0.2,
        brightness_score=0.5,
        quality_level=QualityLevel.HIGH,
        model_version="quality_baseline_v1",
    )


def test_decision_features_use_only_scene_and_quality_contract_values() -> None:
    from decision.model import build_decision_features

    features = build_decision_features(_scene(), _quality())

    assert tuple(features.shape) == (11,)
    assert features.tolist() == pytest.approx(
        [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.8, 0.4, 0.2, 0.5]
    )


def test_decision_features_reject_mismatched_contract_identity() -> None:
    from decision.model import DecisionModelError, build_decision_features

    quality = _quality()
    mismatched_scene = SceneResult(
        frame_id="other_frame",
        trace_id=quality.trace_id,
        scene_label=SceneLabel.SEA,
        sensor_type=SensorType.IR,
        scene_confidence=0.9,
        model_version="scene_v1",
    )

    with pytest.raises(DecisionModelError, match="frame_id"):
        build_decision_features(mismatched_scene, quality)


def test_learned_decision_engine_returns_only_a_detector_request(tmp_path) -> None:
    from decision.adapter import LearnedDecisionEngine
    from decision.model import DecisionPolicyNetwork

    model = DecisionPolicyNetwork()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.network[2].bias.copy_(torch.tensor([-1.0, 1.0]))
    model_path = tmp_path / "model.pth"
    torch.save(model.state_dict(), model_path)

    strategy = LearnedDecisionEngine(model_path).plan(
        _scene(sensor_type=SensorType.SAR),
        _quality(),
    )

    assert strategy.detector_id == "det_sar"
    assert strategy.fallback_used is False
    assert strategy.strategy_version == "decision_v1"
    assert strategy.preprocess_ops == ("raw",)


def test_learned_decision_engine_falls_back_for_unknown_sensor(tmp_path) -> None:
    from decision.adapter import LearnedDecisionEngine
    from decision.model import DecisionPolicyNetwork

    model_path = tmp_path / "model.pth"
    torch.save(DecisionPolicyNetwork().state_dict(), model_path)

    strategy = LearnedDecisionEngine(model_path).plan(
        _scene(sensor_type=SensorType.UNKNOWN),
        _quality(),
    )

    assert strategy.detector_id == "baseline"
    assert strategy.fallback_used is True
    assert strategy.warnings == ("unknown_sensor",)


@pytest.mark.parametrize(
    ("sensor_type", "expected_target"),
    [(SensorType.IR, 0), (SensorType.SAR, 1)],
)
def test_policy_target_uses_only_known_sensor_expert(
    sensor_type: SensorType,
    expected_target: int,
) -> None:
    from decision.model import policy_target_for_sensor

    assert policy_target_for_sensor(sensor_type) == expected_target


def test_policy_target_rejects_unknown_sensor() -> None:
    from decision.model import DecisionModelError, policy_target_for_sensor

    with pytest.raises(DecisionModelError, match="unknown sensor"):
        policy_target_for_sensor(SensorType.UNKNOWN)


def test_learned_decision_adapter_preserves_the_registered_model_identity(tmp_path: Path) -> None:
    from decision.adapter import LearnedDecisionEngine
    from decision.model import DecisionPolicyNetwork

    model_path = tmp_path / "model.pth"
    torch.save(DecisionPolicyNetwork().state_dict(), model_path)

    strategy = LearnedDecisionEngine(
        model_path,
        model_version="decision_v1@1.0.0",
    ).plan(_scene(), _quality())

    assert strategy.strategy_version == "decision_v1@1.0.0"


def test_formal_decision_config_has_only_train_and_validation_splits() -> None:
    from decision.experiment import load_decision_config

    root = Path(__file__).resolve().parents[1]
    config = load_decision_config(root / "decision" / "configs" / "decision_v1.yaml")

    assert config.model_id == "decision_v1"
    assert config.seed == 20260705
    assert config.training_splits == ("train", "val")
    assert config.detector_classes == ("det_ir", "det_sar")
    assert config.feature_dim == 11


@pytest.mark.parametrize("invalid_learning_rate", ["-0.01", "nan", "inf"])
def test_formal_decision_config_rejects_nonpositive_or_nonfinite_learning_rate(
    tmp_path: Path,
    invalid_learning_rate: str,
) -> None:
    from decision.experiment import DecisionExperimentError, load_decision_config

    root = Path(__file__).resolve().parents[1]
    source = root / "decision" / "configs" / "decision_v1.yaml"
    config_path = tmp_path / "decision_v1.yaml"
    config_path.write_text(
        source.read_text(encoding="utf-8").replace("learning_rate: 0.01", f"learning_rate: {invalid_learning_rate}"),
        encoding="utf-8",
    )

    with pytest.raises(DecisionExperimentError, match="learning_rate must be finite and positive"):
        load_decision_config(config_path)


def test_decision_training_row_selection_never_accepts_test_rows() -> None:
    from decision.train import select_policy_rows

    rows = [
        {"filename": "train.png", "split": "train"},
        {"filename": "val.png", "split": "val"},
        {"filename": "test.png", "split": "test"},
    ]

    assert select_policy_rows(rows, "train") == [rows[0]]
    assert select_policy_rows(rows, "val") == [rows[1]]
    with pytest.raises(ValueError, match="train or val"):
        select_policy_rows(rows, "test")


def test_decision_provenance_records_the_python_runtime(tmp_path: Path) -> None:
    from decision.experiment import load_decision_config
    from decision.train import _decision_provenance

    root = Path(__file__).resolve().parents[1]
    base_config = load_decision_config(root / "decision" / "configs" / "decision_v1.yaml")
    scene_weight = tmp_path / "scene_v1.pth"
    scene_weight.write_bytes(b"scene-weight-for-provenance")
    config = replace(base_config, scene_model_path=scene_weight)
    provenance = _decision_provenance(config)

    assert provenance["environment"]["python"] == sys.version.split()[0]


def test_decision_provenance_rejects_a_missing_formal_scene_weight(tmp_path: Path) -> None:
    from decision.experiment import DecisionExperimentError, load_decision_config
    from decision.train import _decision_provenance

    root = Path(__file__).resolve().parents[1]
    base_config = load_decision_config(root / "decision" / "configs" / "decision_v1.yaml")
    config = replace(base_config, scene_model_path=tmp_path / "missing_scene.pth")

    with pytest.raises(DecisionExperimentError, match="formal scene weight does not exist"):
        _decision_provenance(config)


def test_formal_decision_export_writes_runtime_checked_onnx_artifacts(tmp_path: Path) -> None:
    from decision.experiment import load_decision_config
    from decision.export_onnx import export_formal_decision_onnx
    from decision.model import DecisionPolicyNetwork

    root = Path(__file__).resolve().parents[1]
    base_config = load_decision_config(root / "decision" / "configs" / "decision_v1.yaml")
    output_root = tmp_path / "artifacts"
    output_root.mkdir()
    torch.save(
        DecisionPolicyNetwork(hidden_size=base_config.hidden_size).state_dict(),
        output_root / "model.pth",
    )
    scene_weight = tmp_path / "scene_v1.pth"
    scene_weight.write_bytes(b"scene-weight-for-provenance")
    config = replace(
        base_config,
        output_root=output_root,
        scene_model_path=scene_weight,
    )

    result = export_formal_decision_onnx(config)

    assert result.onnx_path.is_file()
    assert result.model_spec_path.is_file()
    assert result.reference_input_path.is_file()
    assert result.reference_output_path.is_file()
    assert result.max_abs_diff < 1e-5
    assert np.load(result.reference_input_path).shape == (1, 11)
    assert np.load(result.reference_output_path).shape == (1, 2)
    spec = yaml.safe_load(result.model_spec_path.read_text(encoding="utf-8"))
    assert spec["inputs"][0]["name"] == "features"
    assert spec["inputs"][0]["shape"] == [1, 11]
    assert spec["outputs"][0]["name"] == "logits"
    assert spec["outputs"][0]["shape"] == [1, 2]
    assert spec["runtime_check"]["reference_backend"] == "pytorch"


def test_onnx_decision_engine_returns_only_a_detector_request(tmp_path: Path) -> None:
    """The CPU ONNX adapter preserves the DecisionEngine contract boundary."""
    pytest.importorskip("onnxruntime")
    from decision.model import DecisionPolicyNetwork
    from decision.onnx_adapter import OnnxDecisionEngine

    model = DecisionPolicyNetwork()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.network[2].bias.copy_(torch.tensor([-1.0, 1.0]))
    onnx_path = tmp_path / "decision.onnx"
    torch.onnx.export(
        model,
        torch.zeros((1, 11), dtype=torch.float32),
        onnx_path,
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
    )

    strategy = OnnxDecisionEngine(
        onnx_path,
        model_version="decision_v1@1.0.0",
    ).plan(_scene(sensor_type=SensorType.IR), _quality())

    assert strategy.detector_id == "det_sar"
    assert strategy.fallback_used is False
    assert strategy.strategy_version == "decision_v1@1.0.0"
