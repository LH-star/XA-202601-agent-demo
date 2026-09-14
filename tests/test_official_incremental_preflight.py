"""Official Round 1 preflight guards for incremental detector training."""

from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path

import pytest
import yaml

from common.errors import ConfigError

from incremental.train_incremental import (
    _candidate_artifact_name,
    _save_metadata,
    main,
    validate_official_incremental_preflight,
)


_CLASS_NAMES = (
    "soldier",
    "small_aircraft",
    "warship",
    "tank",
    "patrol_boat",
    "armored_vehicle",
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write_validation_evidence(output_dir: Path) -> dict:
    train_list = output_dir / "train_list.txt"
    val_list = output_dir / "val_list.txt"
    train_list.write_text("train.png\n", encoding="utf-8")
    val_list.write_text("val.png\n", encoding="utf-8")
    evidence = {
        "strategy": "stratified_holdout_v1",
        "fraction": 0.2,
        "seed": 20260705,
        "train_images": 1,
        "val_images": 1,
        "train_class_ids": [2, 3, 4, 5],
        "val_class_ids": [2, 3, 4, 5],
        "train_list_sha256": sha256(train_list.read_bytes()).hexdigest(),
        "val_list_sha256": sha256(val_list.read_bytes()).hexdigest(),
    }
    (output_dir / "incremental_data.yaml").write_text(
        yaml.safe_dump(
            {
                "train": train_list.as_posix(),
                "val": val_list.as_posix(),
                "validation_split": evidence,
            }
        ),
        encoding="utf-8",
    )
    return evidence


def _official_config(
    tmp_path: Path,
    *,
    detector_id: str = "det_ir",
    sensor_type: str = "IR",
    manifest_sensor: str = "IR",
) -> dict:
    root = tmp_path / "round_1"
    (root / "images" / "incremental").mkdir(parents=True)
    (root / "labels" / "incremental").mkdir(parents=True)
    (root / "classes.txt").write_text("\n".join(_CLASS_NAMES) + "\n", encoding="utf-8")
    (root / "images" / "incremental" / "sample.png").write_bytes(b"png")
    (root / "labels" / "incremental" / "sample.txt").write_text(
        "2 0.50 0.50 0.10 0.10\n4 0.50 0.50 0.10 0.10\n", encoding="utf-8"
    )
    manifest = root / "incremental_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "image_path",
                "label_path",
                "split",
                "stage",
                "class_ids",
                "sensor_type",
                "scene_label",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "images/incremental/sample.png",
                "label_path": "labels/incremental/sample.txt",
                "split": "incremental",
                "stage": "incremental_round_1",
                "class_ids": "2|4",
                "sensor_type": manifest_sensor,
                "scene_label": "sea",
            }
        )
    return {
        "experiment": {
            "proxy_split": {"old_class_ids": [0, 1, 2, 3], "new_class_ids": [4, 5]},
        },
        "official_round": {"stage": "incremental_round_1", "sensor_type": sensor_type},
        "incremental_data": {
            "manifest": str(manifest),
            "classes_path": str(root / "classes.txt"),
            "class_filter": [0, 1, 2, 3, 4, 5],
            "stage_filter": ["incremental_round_1"],
            "validation": {
                "strategy": "stratified_holdout_v1",
                "fraction": 0.2,
                "seed": 20260705,
            },
        },
        "base_model": {"detector_id": detector_id, "class_count": 4},
    }


def test_official_preflight_accepts_matching_ir_manifest_and_detector(tmp_path: Path) -> None:
    result = validate_official_incremental_preflight(_official_config(tmp_path))

    assert result == {
        "stage": "incremental_round_1",
        "sensor_type": "IR",
        "detector_id": "det_ir",
        "sample_count": 1,
        "new_class_ids": [4, 5],
    }


def test_official_preflight_rejects_stale_new_only_preparation(tmp_path: Path) -> None:
    config = _official_config(tmp_path)
    (tmp_path / "round_1/labels/incremental/sample.txt").write_text(
        "4 0.50 0.50 0.10 0.10\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="provenance.*fresh"):
        validate_official_incremental_preflight(config)


def test_official_preflight_accepts_old_only_r2_image(tmp_path: Path) -> None:
    config = _official_config(tmp_path)
    manifest = Path(config["incremental_data"]["manifest"])
    manifest.write_text(manifest.read_text().replace("2|4", "2"), encoding="utf-8")
    (tmp_path / "round_1/labels/incremental/sample.txt").write_text(
        "2 0.50 0.50 0.10 0.10\n", encoding="utf-8"
    )
    assert validate_official_incremental_preflight(config)["sample_count"] == 1


def test_official_preflight_rejects_sar_row_in_ir_manifest(tmp_path: Path) -> None:
    config = _official_config(tmp_path, manifest_sensor="SAR")

    with pytest.raises(SystemExit, match="sensor"):
        validate_official_incremental_preflight(config)


def test_official_preflight_rejects_wrong_detector_for_sensor(tmp_path: Path) -> None:
    config = _official_config(tmp_path, detector_id="det_sar")

    with pytest.raises(SystemExit, match="detector"):
        validate_official_incremental_preflight(config)


def test_official_preflight_accepts_raw_incremental_training_from_optimized_sar_base(tmp_path: Path) -> None:
    config = _official_config(tmp_path, detector_id="det_sar", manifest_sensor="SAR")
    config["official_round"]["sensor_type"] = "SAR"
    config["base_model"]["model_version"] = "det_sar_opt_v1"
    config["preprocessing"] = {"mode": "raw"}

    result = validate_official_incremental_preflight(config)

    assert result["sensor_type"] == "SAR"


def test_optimized_base_round_configs_keep_candidate_outputs_and_preprocessing_distinct() -> None:
    ir = yaml.safe_load((REPOSITORY_ROOT / "incremental/configs/official_round_1_ir.yaml").read_text(encoding="utf-8"))
    sar = yaml.safe_load((REPOSITORY_ROOT / "incremental/configs/official_round_1_sar.yaml").read_text(encoding="utf-8"))

    assert ir["preprocessing"]["mode"] == "raw"
    assert sar["preprocessing"]["mode"] == "raw"
    for config in (ir, sar):
        assert config["incremental_data"]["class_filter"] == list(range(6))
        assert "incremental_round_1_full_labels" in config["incremental_data"]["manifest"]
        assert config["incremental_data"]["validation"] == {
            "strategy": "stratified_holdout_v1",
            "fraction": 0.2,
            "seed": 20260705,
        }
    assert ir["output"]["dir"] == "artifacts/models/incremental/round_1_optimized_base/ir"
    assert sar["output"]["dir"] == "artifacts/models/incremental/round_1_optimized_base/sar"
    assert "round_1/" not in ir["output"]["dir"]
    assert "round_1/" not in sar["output"]["dir"]


@pytest.mark.parametrize(
    "validation",
    (
        None,
        {"strategy": "random_holdout", "fraction": 0.2, "seed": 20260705},
        {"strategy": "stratified_holdout_v1", "fraction": 0.25, "seed": 20260705},
        {"strategy": "stratified_holdout_v1", "fraction": 0.2, "seed": 7},
    ),
)
def test_official_preflight_freezes_independent_validation_policy(
    tmp_path: Path,
    validation: dict | None,
) -> None:
    config = _official_config(tmp_path)
    if validation is None:
        config["incremental_data"].pop("validation")
    else:
        config["incremental_data"]["validation"] = validation

    with pytest.raises(SystemExit, match="validation"):
        validate_official_incremental_preflight(config)


def test_official_dry_run_preflights_without_creating_training_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _official_config(tmp_path)
    output_dir = tmp_path / "candidate_output"
    config.update(
        {
            "experiment": {
                **config["experiment"],
                "name": "official_incremental_round_1_ir",
                "method": "kd_lwf",
                "seed": 20260705,
                "data_version": "datasets_r2_inc_train",
            },
            "base_model": {**config["base_model"], "model_version": "det_ir_v1", "checkpoint": None},
            "output": {"dir": str(output_dir)},
        }
    )
    config_path = tmp_path / "official.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    main(["--config", str(config_path), "--dry-run"])

    assert not output_dir.exists()
    assert '"sample_count": 1' in capsys.readouterr().out


def test_official_round_metadata_does_not_use_proxy_candidate_identity(tmp_path: Path) -> None:
    config = _official_config(tmp_path)
    config["experiment"].update({"name": "official_incremental_round_1_ir", "method": "kd_lwf"})
    config["base_model"].update({"model_version": "det_ir_v1", "checkpoint": None})
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _write_validation_evidence(output_dir)
    checkpoint = output_dir / _candidate_artifact_name(config)
    checkpoint.write_bytes(b"checkpoint")

    metadata = _save_metadata(
        output_dir,
        config,
        checkpoint,
        training_time_ms=1.0,
        convergence_log=[],
        total_iterations=0,
        official_eligible=True,
    )

    assert checkpoint.name == "candidate_round_1.pt"
    assert metadata["candidate_model_version"] == "det_ir_v1_inc_r2_round_1"
    assert "proxy" not in metadata["candidate_model_version"]


def test_official_round_metadata_records_three_stage_preprocessing(tmp_path: Path) -> None:
    config = _official_config(tmp_path)
    config["experiment"].update({"name": "official_incremental_round_1_ir", "method": "kd_lwf"})
    config["base_model"].update(
        {
            "model_version": "det_ir_opt_v1",
            "checkpoint": None,
            "preprocessing_mode": "raw",
        }
    )
    config["preprocessing"] = {"mode": "raw", "runtime_mode": "raw"}
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _write_validation_evidence(output_dir)
    checkpoint = output_dir / _candidate_artifact_name(config)
    checkpoint.write_bytes(b"checkpoint")

    metadata = _save_metadata(
        output_dir,
        config,
        checkpoint,
        training_time_ms=1.0,
        convergence_log=[],
        total_iterations=0,
        official_eligible=True,
    )

    assert metadata["preprocessing"] == {
        "base_train_mode": "raw",
        "incremental_train_mode": "raw",
        "runtime_mode": "raw",
        "evidence": "declared",
    }


def test_official_round_metadata_records_resolved_validation_evidence(tmp_path: Path) -> None:
    config = _official_config(tmp_path)
    config["experiment"].update({"name": "official_incremental_round_1_ir", "method": "kd_lwf"})
    config["base_model"].update({"model_version": "det_ir_v1", "checkpoint": None})
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    expected_evidence = _write_validation_evidence(output_dir)
    checkpoint = output_dir / _candidate_artifact_name(config)
    checkpoint.write_bytes(b"checkpoint")

    metadata = _save_metadata(
        output_dir,
        config,
        checkpoint,
        training_time_ms=1.0,
        convergence_log=[],
        total_iterations=0,
        official_eligible=True,
    )

    assert metadata["validation_split"] == expected_evidence


def test_official_round_metadata_rejects_missing_validation_evidence(tmp_path: Path) -> None:
    config = _official_config(tmp_path)
    config["experiment"].update({"name": "official_incremental_round_1_ir", "method": "kd_lwf"})
    config["base_model"].update({"model_version": "det_ir_v1", "checkpoint": None})
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    checkpoint = output_dir / _candidate_artifact_name(config)
    checkpoint.write_bytes(b"checkpoint")

    with pytest.raises(RuntimeError, match="validation evidence"):
        _save_metadata(
            output_dir,
            config,
            checkpoint,
            training_time_ms=1.0,
            convergence_log=[],
            total_iterations=0,
            official_eligible=True,
        )


@pytest.mark.parametrize("failure_mode", ("count_mismatch", "overlap"))
def test_official_round_metadata_rejects_invalid_validation_membership(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    config = _official_config(tmp_path)
    config["experiment"].update({"name": "official_incremental_round_1_ir", "method": "kd_lwf"})
    config["base_model"].update({"model_version": "det_ir_v1", "checkpoint": None})
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    evidence = _write_validation_evidence(output_dir)
    data_path = output_dir / "incremental_data.yaml"
    data_config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if failure_mode == "count_mismatch":
        evidence["train_images"] = 2
    else:
        val_list = output_dir / "val_list.txt"
        val_list.write_text("train.png\n", encoding="utf-8")
        evidence["val_list_sha256"] = sha256(val_list.read_bytes()).hexdigest()
    data_config["validation_split"] = evidence
    data_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    checkpoint = output_dir / _candidate_artifact_name(config)
    checkpoint.write_bytes(b"checkpoint")

    with pytest.raises(RuntimeError, match="validation evidence"):
        _save_metadata(
            output_dir,
            config,
            checkpoint,
            training_time_ms=1.0,
            convergence_log=[],
            total_iterations=0,
            official_eligible=True,
        )


def test_official_config_rejects_synthetic_smoke_mode(tmp_path: Path) -> None:
    config = _official_config(tmp_path)
    config.update(
        {
            "experiment": {
                **config["experiment"],
                "name": "official_incremental_round_1_ir",
                "method": "kd_lwf",
                "seed": 20260705,
                "data_version": "datasets_r2_inc_train",
            },
            "base_model": {**config["base_model"], "checkpoint": None},
            "output": {"dir": str(tmp_path / "output")},
        }
    )
    config_path = tmp_path / "official.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(SystemExit, match="synthetic-smoke"):
        main(["--config", str(config_path), "--synthetic-smoke"])


def test_official_training_verifies_registry_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _official_config(tmp_path)
    output_dir = tmp_path / "candidate_output"
    config.update(
        {
            "experiment": {
                **config["experiment"],
                "name": "official_incremental_round_1_ir",
                "method": "kd_lwf",
                "seed": 20260705,
                "data_version": "datasets_r2_inc_train",
            },
            "training": {
                "epochs": 1,
                "batch_size": 1,
                "learning_rate": 0.001,
                "weight_decay": 0.0005,
                "distillation_backend": "ultralytics_feature_distillation",
                "distillation_weight": 0.5,
                "device": "cpu",
                "imgsz": 64,
            },
            "base_model": {
                **config["base_model"],
                "model_version": "det_ir_v1",
                "checkpoint": None,
            },
            "output": {"dir": str(output_dir)},
        }
    )
    config_path = tmp_path / "official.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    checkpoint = tmp_path / "base.pt"
    checkpoint.write_bytes(b"base")
    registry = tmp_path / "registry.yaml"
    registry.write_text("registry_version: '1.0'\nmodels: []\n", encoding="utf-8")
    calls = []

    def reject_checkpoint(**kwargs):
        calls.append(kwargs)
        raise ConfigError("sha256 mismatch for registered base model det_ir_v1")

    monkeypatch.setattr(
        "incremental.train_incremental.verify_registered_checkpoint",
        reject_checkpoint,
        raising=False,
    )

    with pytest.raises(ConfigError, match="sha256 mismatch"):
        main(
            [
                "--config",
                str(config_path),
                "--base-checkpoint",
                str(checkpoint),
                "--registry",
                str(registry),
            ]
        )

    assert calls == [
        {
            "model_version": "det_ir_v1",
            "checkpoint_path": checkpoint,
            "registry_path": registry,
        }
    ]
    assert not output_dir.exists()
