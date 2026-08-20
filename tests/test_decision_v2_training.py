"""Decision v2 trains only from leakage-safe reward evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from common.contracts import Split
from decision.reward_artifacts import CandidateProvenance, DecisionRewardRecord, write_decision_reward_records


_HASH = "a" * 64


def _provenance(candidate_id: str) -> CandidateProvenance:
    return CandidateProvenance(
        model_id=f"{candidate_id}_model",
        model_version="1.0.0",
        model_sha256=_HASH,
        training_manifest_sha256="b" * 64,
    )


def _record(
    frame_id: str,
    *,
    split: Split,
    ir_utility: float,
    sar_utility: float,
) -> DecisionRewardRecord:
    return DecisionRewardRecord(
        frame_id=frame_id,
        split=split,
        source="cross_fitted" if split is Split.TRAIN else "held_out_validation",
        fold_id="fold_0" if split is Split.TRAIN else None,
        candidate_utilities={"det_ir": ir_utility, "det_sar": sar_utility},
        candidate_provenance={
            "det_ir": _provenance("det_ir"),
            "det_sar": _provenance("det_sar"),
        },
    )


def _write_config(path: Path, output_root: Path, **overrides: object) -> Path:
    values: dict[str, object] = {
        "model_id": "decision_v2_candidate",
        "model_version": "2.0.0-candidate",
        "seed": 20260705,
        "output_root": str(output_root),
        "training_split": "train",
        "validation_split": "val",
        "candidate_ids": ["det_ir", "det_sar"],
        "feature_dim": 11,
        "hidden_size": 4,
        "epochs": 12,
        "batch_size": 2,
        "learning_rate": 0.05,
        "device": "cpu",
    }
    values.update(overrides)
    def yaml_value(value: object) -> str:
        if isinstance(value, str):
            return json.dumps(value.replace("\\", "/"))
        return json.dumps(value)

    path.write_text(
        "\n".join(f"{key}: {yaml_value(value)}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )
    return path


def _write_evidence(path: Path) -> Path:
    write_decision_reward_records(
        path,
        (
            _record("train-ir", split=Split.TRAIN, ir_utility=1.0, sar_utility=0.0),
            _record("train-sar", split=Split.TRAIN, ir_utility=0.0, sar_utility=1.0),
            _record("val-ir", split=Split.VAL, ir_utility=1.0, sar_utility=0.0),
            _record("val-sar", split=Split.VAL, ir_utility=0.0, sar_utility=1.0),
        ),
    )
    return path


def _synthetic_provider(record: DecisionRewardRecord) -> torch.Tensor:
    return torch.tensor(
        [1.0 if record.frame_id.endswith("ir") else 0.0] + [0.0] * 10,
        dtype=torch.float32,
    )


def test_choose_reward_target_prefers_ir_when_utilities_tie() -> None:
    from decision.v2_experiment import DecisionV2ExperimentError, choose_reward_target

    assert choose_reward_target({"det_ir": 0.5, "det_sar": 0.5}) == 0
    assert choose_reward_target({"det_ir": 0.2, "det_sar": 0.7}) == 1
    with pytest.raises(DecisionV2ExperimentError, match="exactly det_ir and det_sar"):
        choose_reward_target({"det_ir": 0.5})
    with pytest.raises(DecisionV2ExperimentError, match="finite"):
        choose_reward_target({"det_ir": float("nan"), "det_sar": 0.5})


def test_train_v2_selects_only_cross_fitted_train_and_held_out_validation(tmp_path: Path) -> None:
    from decision.v2_experiment import load_decision_v2_config, train_decision_v2

    evidence = _write_evidence(tmp_path / "reward.jsonl")
    config = load_decision_v2_config(_write_config(tmp_path / "config.yaml", tmp_path / "models"))
    seen: list[tuple[str, str, str]] = []

    def provider(record: DecisionRewardRecord) -> torch.Tensor:
        seen.append((record.frame_id, record.split.value, record.source))
        return _synthetic_provider(record)

    report = train_decision_v2(config, evidence, feature_provider=provider)

    assert report["train_count"] == 2
    assert report["val_count"] == 2
    assert seen == [
        ("train-ir", "train", "cross_fitted"),
        ("train-sar", "train", "cross_fitted"),
        ("val-ir", "val", "held_out_validation"),
        ("val-sar", "val", "held_out_validation"),
    ]


def test_train_v2_writes_candidate_only_report_with_validation_utility(tmp_path: Path) -> None:
    from decision.v2_experiment import load_decision_v2_config, train_decision_v2

    evidence = _write_evidence(tmp_path / "reward.jsonl")
    output_root = tmp_path / "models"
    config = load_decision_v2_config(_write_config(tmp_path / "config.yaml", output_root))

    report = train_decision_v2(config, evidence, feature_provider=_synthetic_provider)

    saved = json.loads((output_root / "report.json").read_text(encoding="utf-8"))
    assert saved == report
    assert report["status"] == "candidate_not_promoted"
    assert report["model_id"] == "decision_v2_candidate"
    assert report["model_version"] == "2.0.0-candidate"
    assert report["candidate_ids"] == ["det_ir", "det_sar"]
    assert report["evidence_sha256"] == hashlib.sha256(evidence.read_bytes()).hexdigest()
    assert isinstance(report["validation_mean_utility"], float)
    assert set(report["validation_route_counts"]) == {"det_ir", "det_sar"}
    assert sum(report["validation_route_counts"].values()) == 2
    assert (output_root / "model.pth").is_file()


def test_train_v2_rejects_missing_or_test_evidence_without_calling_provider(tmp_path: Path) -> None:
    from decision.v2_experiment import DecisionV2ExperimentError, load_decision_v2_config, train_decision_v2

    config = load_decision_v2_config(_write_config(tmp_path / "config.yaml", tmp_path / "models"))
    with pytest.raises(DecisionV2ExperimentError, match="missing evidence"):
        train_decision_v2(config, tmp_path / "missing.jsonl", feature_provider=_synthetic_provider)

    invalid = tmp_path / "test.jsonl"
    invalid.write_text(
        json.dumps(
            {
                "evidence_version": "decision_reward_v2",
                "frame_id": "test-001",
                "split": "test",
                "source": "cross_fitted",
                "fold_id": "fold_0",
                "candidate_utilities": {"det_ir": 1.0, "det_sar": 0.0},
                "candidate_provenance": {
                    "det_ir": _provenance("det_ir").to_dict(),
                    "det_sar": _provenance("det_sar").to_dict(),
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def forbidden_provider(record: DecisionRewardRecord) -> torch.Tensor:
        raise AssertionError(f"test evidence was consumed: {record.frame_id}")

    with pytest.raises(DecisionV2ExperimentError, match="invalid evidence"):
        train_decision_v2(config, invalid, feature_provider=forbidden_provider)


def test_v2_config_rejects_test_training_split(tmp_path: Path) -> None:
    from decision.v2_experiment import DecisionV2ExperimentError, load_decision_v2_config

    config_path = _write_config(
        tmp_path / "bad.yaml",
        tmp_path / "models",
        training_split="test",
    )

    with pytest.raises(DecisionV2ExperimentError, match="training_split must be train"):
        load_decision_v2_config(config_path)


def test_train_v2_cli_requires_evidence_and_runs_with_injected_cpu_config(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from decision.train_v2 import main

    config = _write_config(tmp_path / "config.yaml", tmp_path / "models")
    with pytest.raises(SystemExit, match="2"):
        main(["--config", str(config)])

    evidence = _write_evidence(tmp_path / "reward.jsonl")
    monkeypatch.setattr(
        "decision.v2_experiment.default_feature_provider",
        lambda config: _synthetic_provider,
    )
    assert main(["--config", str(config), "--evidence", str(evidence)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "candidate_not_promoted"
