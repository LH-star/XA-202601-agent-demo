"""Development-only scene candidate experiment tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch


def test_candidate_ranking_is_deterministic_and_prioritizes_macro_f1() -> None:
    from scene_understanding.candidate_experiments import (
        CandidateFoldMetrics,
        summarize_candidate_folds,
    )

    reports = [
        CandidateFoldMetrics("scene_baseline", 0, 0.70, 0.60),
        CandidateFoldMetrics("scene_baseline", 1, 0.72, 0.70),
        CandidateFoldMetrics("scene_robust_intensity", 0, 0.71, 0.55),
        CandidateFoldMetrics("scene_robust_intensity", 1, 0.73, 0.65),
    ]

    summaries = summarize_candidate_folds(reports, expected_fold_count=2)

    assert [summary.candidate_id for summary in summaries] == [
        "scene_robust_intensity",
        "scene_baseline",
    ]
    assert summaries[0].mean_macro_f1 == pytest.approx(0.72)


def test_candidate_metrics_reject_non_finite_values() -> None:
    from scene_understanding.candidate_experiments import CandidateExperimentError, CandidateFoldMetrics

    with pytest.raises(CandidateExperimentError, match="finite"):
        CandidateFoldMetrics("scene_baseline", 0, float("nan"), 0.5)


def test_candidate_transforms_produce_formal_tensor_shape() -> None:
    from scene_understanding.preprocessing import build_scene_candidate_train_transform

    image = Image.fromarray(np.full((64, 96, 3), 127, dtype=np.uint8), mode="RGB")
    for candidate_id in ("scene_baseline", "scene_robust_intensity"):
        tensor = build_scene_candidate_train_transform(candidate_id)(image)
        assert tuple(tensor.shape) == (1, 224, 224)
        assert tensor.dtype == torch.float32
        assert bool(tensor.isfinite().all())
    with pytest.raises(ValueError, match="unknown scene candidate"):
        build_scene_candidate_train_transform("unknown")


def test_dry_run_reports_six_jobs_and_never_uses_test(tmp_path: Path) -> None:
    from scene_understanding.candidate_experiments import write_candidate_dry_run_report

    output = tmp_path / "candidate_plan.json"
    report = write_candidate_dry_run_report(
        split_manifest_path=Path("docs/base_split_manifest.csv"),
        output_path=output,
        fold_count=3,
        seed=20260705,
    )

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert report == saved
    assert report["test_used"] is False
    assert report["job_count"] == 6
    assert {job["candidate_id"] for job in report["jobs"]} == {
        "scene_baseline",
        "scene_robust_intensity",
    }


def test_dry_run_cli_writes_a_test_free_plan(tmp_path: Path) -> None:
    output = tmp_path / "candidate_plan.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scene_understanding.run_candidate_experiments",
            "--split-manifest",
            "docs/base_split_manifest.csv",
            "--output",
            str(output),
            "--dry-run",
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert json.loads(result.stdout)["test_used"] is False
    assert json.loads(output.read_text(encoding="utf-8"))["job_count"] == 6


def test_run_cli_forwards_development_fold_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from scene_understanding import run_candidate_experiments

    captured: dict[str, object] = {}

    def fake_runner(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"test_used": False}

    monkeypatch.setattr(run_candidate_experiments, "run_development_candidates", fake_runner)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_candidate_experiments",
            "--run",
            "--config",
            "candidate.yaml",
            "--split-manifest",
            "custom_split.csv",
            "--fold-count",
            "2",
            "--seed",
            "17",
            "--epochs",
            "1",
            "--output",
            "candidate_report.json",
        ],
    )

    run_candidate_experiments.main()

    assert captured == {
        "config_path": "candidate.yaml",
        "split_manifest_path": "custom_split.csv",
        "output_path": "candidate_report.json",
        "fold_count": 2,
        "seed": 17,
        "epochs": 1,
    }


def test_fold_dataset_indices_reject_test_filename() -> None:
    from scene_understanding.candidate_experiments import CandidateExperimentError, fold_dataset_indices

    rows = [{"image_path": "artifacts/yolo_dataset/images/train/a.png"}]
    assert fold_dataset_indices(rows, ("a.png",)) == (0,)
    with pytest.raises(CandidateExperimentError, match="unknown scene-manifest filename"):
        fold_dataset_indices(rows, ("test.png",))
