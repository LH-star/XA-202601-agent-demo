"""Tests for the leakage-safe Decision v2 detector OOF orchestrator."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest


_FIELDS = (
    "filename",
    "split",
    "group",
    "sensor_type",
    "scene_label",
    "image_sha256",
    "label_sha256",
)


def _row(filename: str, split: str, group: str, sensor: str = "IR") -> dict[str, str]:
    return {
        "filename": filename,
        "split": split,
        "group": group,
        "sensor_type": sensor,
        "scene_label": "air",
        "image_sha256": "a" * 64,
        "label_sha256": "b" * 64,
    }


def _write_manifest(path: Path) -> Path:
    rows = [
        *[_row(f"ir_train_{index}.png", "train", str(index), "IR") for index in range(3)],
        *[_row(f"sar_train_{index}.png", "train", str(index), "SAR") for index in range(3)],
        _row("ir_val_0.png", "val", "val-0", "IR"),
        _row("sar_val_0.png", "val", "val-0", "SAR"),
        _row("ir_test_0.png", "test", "test-0", "IR"),
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_oof_plan_has_train_only_group_folds_and_two_candidates(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import build_oof_experiment_plan

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    plan = build_oof_experiment_plan(
        manifest,
        output_root=tmp_path / "run",
        fold_count=3,
        seed=20260705,
    )

    assert len(plan.folds) == 3
    assert len(plan.jobs) == 8
    assert {job.candidate_id for job in plan.jobs} == {"det_ir", "det_sar"}
    assert {job.phase for job in plan.jobs} == {"cross_fitted", "held_out_validation"}
    assert all("test" not in filename for fold in plan.folds for filename in fold.validation_filenames)
    assert {filename for fold in plan.folds for filename in fold.validation_filenames} == {
        f"ir_train_{index}.png" for index in range(3)
    } | {f"sar_train_{index}.png" for index in range(3)}
    assert all(
        job.prediction_filenames == ("ir_val_0.png", "sar_val_0.png")
        for job in plan.jobs
        if job.phase == "held_out_validation"
    )
    assert plan.test_used is False


def test_dry_run_writes_plan_but_cpu_execute_refuses_before_creating_run(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    dataset_root = tmp_path / "dataset"

    plan = run_decision_v2_experiment(
        dataset_root,
        manifest_path=manifest,
        output_root=tmp_path / "dry-run",
        execute=False,
        cuda_available=lambda: False,
    )
    assert plan.output_root == (tmp_path / "dry-run").resolve()
    assert (tmp_path / "dry-run" / "plan.json").is_file()

    execute_root = tmp_path / "execute"
    with pytest.raises(DecisionV2OofError, match="CUDA"):
        run_decision_v2_experiment(
            dataset_root,
            manifest_path=manifest,
            output_root=execute_root,
            execute=True,
            cuda_available=lambda: False,
        )
    assert not execute_root.exists()
