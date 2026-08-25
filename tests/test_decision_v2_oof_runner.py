"""Tests for the leakage-safe Decision v2 detector OOF orchestrator."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

from PIL import Image
import pytest
import torch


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


def test_resume_rejects_missing_predictions_without_requiring_cuda(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    output_root = tmp_path / "run"
    run_decision_v2_experiment(
        tmp_path / "dataset",
        manifest_path=manifest,
        output_root=output_root,
    )

    with pytest.raises(DecisionV2OofError, match="missing detector predictions"):
        run_decision_v2_experiment(
            tmp_path / "dataset",
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
            cuda_available=lambda: False,
        )


def test_resume_rejects_prediction_symbolic_link(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    output_root = tmp_path / "run"
    run_decision_v2_experiment(
        tmp_path / "dataset",
        manifest_path=manifest,
        output_root=output_root,
    )
    external_prediction = tmp_path / "external_predictions.jsonl"
    external_prediction.write_text("", encoding="utf-8")
    prediction_link = output_root / "detector_predictions.jsonl"
    try:
        prediction_link.symlink_to(external_prediction)
    except OSError:
        pytest.skip("symbolic links are unavailable in this test environment")

    with pytest.raises(DecisionV2OofError, match="must not be a symbolic link"):
        run_decision_v2_experiment(
            tmp_path / "dataset",
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
        )


def test_resume_rejects_stored_plan_that_differs_from_current_inputs(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    output_root = tmp_path / "run"
    run_decision_v2_experiment(
        tmp_path / "dataset",
        manifest_path=manifest,
        output_root=output_root,
    )
    plan_path = output_root / "plan.json"
    stored_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    stored_plan["seed"] = 7
    plan_path.write_text(json.dumps(stored_plan, allow_nan=False), encoding="utf-8")

    with pytest.raises(DecisionV2OofError, match="stored OOF plan does not match"):
        run_decision_v2_experiment(
            tmp_path / "dataset",
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
        )


def test_resume_rejects_stored_plan_with_json_type_drift(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    output_root = tmp_path / "run"
    run_decision_v2_experiment(
        tmp_path / "dataset",
        manifest_path=manifest,
        output_root=output_root,
    )
    plan_path = output_root / "plan.json"
    stored_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    stored_plan["test_used"] = 0
    plan_path.write_text(json.dumps(stored_plan, allow_nan=False), encoding="utf-8")

    with pytest.raises(DecisionV2OofError, match="stored OOF plan does not match"):
        run_decision_v2_experiment(
            tmp_path / "dataset",
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
        )


def test_resume_rejects_stored_plan_with_duplicate_json_key(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    output_root = tmp_path / "run"
    run_decision_v2_experiment(
        tmp_path / "dataset",
        manifest_path=manifest,
        output_root=output_root,
    )
    plan_path = output_root / "plan.json"
    stored_text = plan_path.read_text(encoding="utf-8")
    plan_path.write_text(
        stored_text.replace(
            '"test_used": false,',
            '"test_used": false,\n  "test_used": false,',
            1,
        ),
        encoding="utf-8",
    )

    with pytest.raises(DecisionV2OofError, match="cannot read stored OOF plan"):
        run_decision_v2_experiment(
            tmp_path / "dataset",
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
        )


def test_resume_rejects_overwrite_without_touching_existing_run(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    manifest = _write_manifest(tmp_path / "base_split_manifest.csv")
    output_root = tmp_path / "run"
    run_decision_v2_experiment(
        tmp_path / "dataset",
        manifest_path=manifest,
        output_root=output_root,
    )
    sentinel = output_root / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(DecisionV2OofError, match="resume cannot be combined with overwrite"):
        run_decision_v2_experiment(
            tmp_path / "dataset",
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
            overwrite_artifacts=True,
        )

    assert sentinel.read_text(encoding="utf-8") == "keep"


class _FakeArray:
    def __init__(self, value) -> None:
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value


class _FakeBoxes:
    def __init__(self) -> None:
        self.xyxy = _FakeArray([[1.0, 2.0, 20.0, 30.0]])
        self.conf = _FakeArray([0.9])
        self.cls = _FakeArray([0.0])


class _FakeResult:
    def __init__(self, image_path: str) -> None:
        self.path = image_path
        self.boxes = _FakeBoxes()


class _FakeYolo:
    created: list["_FakeYolo"] = []

    def __init__(self, source: str) -> None:
        self.source = source
        self.train_kwargs = None
        _FakeYolo.created.append(self)

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        weight = Path(kwargs["project"]) / kwargs["name"] / "weights" / "last.pt"
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(kwargs["name"].encode("utf-8"))

    def predict(self, *, source, **kwargs):
        return [_FakeResult(image_path) for image_path in source]


def _write_execution_fixture(tmp_path: Path) -> tuple[Path, Path]:
    dataset_root = tmp_path / "dataset"
    rows = []
    for split, filename, group, sensor in (
        *[("train", f"ir_train_{index}.png", str(index), "IR") for index in range(3)],
        *[("train", f"sar_train_{index}.png", str(index), "SAR") for index in range(3)],
        ("val", "ir_val_0.png", "val-0", "IR"),
        ("val", "sar_val_0.png", "val-0", "SAR"),
        ("test", "ir_test_0.png", "test-0", "IR"),
    ):
        if split != "test":
            image_path = dataset_root / "images" / split / filename
            label_path = dataset_root / "labels" / split / f"{Path(filename).stem}.txt"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (64, 48), 32).save(image_path)
            label_path.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            image_sha = sha256(image_path.read_bytes()).hexdigest()
            label_sha = sha256(label_path.read_bytes()).hexdigest()
        else:
            # A correct runner never opens canonical test paths during this workflow.
            image_sha, label_sha = "c" * 64, "d" * 64
        rows.append(
            {
                "filename": filename,
                "split": split,
                "group": group,
                "sensor_type": sensor,
                "scene_label": "air",
                "image_sha256": image_sha,
                "label_sha256": label_sha,
            }
        )
    manifest = tmp_path / "base_split_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return dataset_root, manifest


def test_executor_trains_sensor_only_with_no_validation_and_writes_complete_predictions(
    tmp_path: Path,
) -> None:
    from tools.run_decision_v2_experiment import (
        build_oof_experiment_plan,
        execute_detector_oof_jobs,
    )

    dataset_root, manifest = _write_execution_fixture(tmp_path)
    output_root = tmp_path / "run"
    plan = build_oof_experiment_plan(manifest, output_root=output_root, fold_count=3)
    _FakeYolo.created = []

    prediction_path = execute_detector_oof_jobs(
        plan,
        dataset_root,
        device="0",
        epochs=1,
        yolo_factory=_FakeYolo,
    )

    rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]
    assert {row["frame_id"] for row in rows} == {
        Path(filename).stem for filename in (*plan.train_filenames, *plan.val_filenames)
    }
    assert all(set(row["candidate_predictions"]) == {"det_ir", "det_sar"} for row in rows)
    assert all(row["split"] in {"train", "val"} for row in rows)
    for row in rows:
        for provenance in row["candidate_provenance"].values():
            training_manifest = (
                output_root / "detector_jobs" / provenance["model_id"] / "training_manifest.csv"
            )
            assert provenance["training_manifest_sha256"] == sha256(
                training_manifest.read_bytes()
            ).hexdigest()
    trainers = [model for model in _FakeYolo.created if model.train_kwargs is not None]
    assert len(trainers) == 8
    assert all(model.train_kwargs["val"] is False for model in trainers)
    for trainer in trainers:
        train_list = Path(trainer.train_kwargs["data"]).with_name("train.txt")
        train_paths = train_list.read_text(encoding="utf-8").splitlines()
        assert train_paths
        assert all("\\images\\train\\" in image_path for image_path in train_paths)


def test_execute_runs_evidence_and_candidate_training_without_opening_test(
    tmp_path: Path,
) -> None:
    from tools.run_decision_v2_experiment import run_decision_v2_experiment

    dataset_root, manifest = _write_execution_fixture(tmp_path)
    output_root = tmp_path / "complete-run"
    _FakeYolo.created = []

    plan = run_decision_v2_experiment(
        dataset_root,
        manifest_path=manifest,
        output_root=output_root,
        device="0",
        epochs=1,
        execute=True,
        cuda_available=lambda: True,
        yolo_factory=_FakeYolo,
        feature_provider=lambda record: torch.zeros(11),
    )

    assert plan.test_used is False
    assert (output_root / "detector_predictions.jsonl").is_file()
    assert (output_root / "decision_v2_evidence.jsonl").is_file()
    assert (output_root / "decision_v2_candidate" / "model.pth").is_file()
    report = json.loads((output_root / "run_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "candidate_not_promoted"
    assert report["test_used"] is False


def test_resume_reuses_complete_predictions_without_running_yolo(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import run_decision_v2_experiment

    dataset_root, manifest = _write_execution_fixture(tmp_path)
    output_root = tmp_path / "recoverable-run"
    _FakeYolo.created = []
    run_decision_v2_experiment(
        dataset_root,
        manifest_path=manifest,
        output_root=output_root,
        device="0",
        epochs=1,
        execute=True,
        cuda_available=lambda: True,
        yolo_factory=_FakeYolo,
        feature_provider=lambda record: torch.zeros(11),
    )
    prediction_path = output_root / "detector_predictions.jsonl"
    prediction_sha256 = sha256(prediction_path.read_bytes()).hexdigest()
    detector_count = len(_FakeYolo.created)
    for file_path in (
        output_root / "decision_v2_evidence.jsonl",
        output_root / "decision_v2_evidence.report.json",
        output_root / "decision_v2_candidate.yaml",
        output_root / "run_report.json",
    ):
        file_path.unlink()
    shutil.rmtree(output_root / "decision_v2_candidate")

    def reject_yolo_creation(source: str):
        raise AssertionError(f"resume must not construct YOLO from {source}")

    plan = run_decision_v2_experiment(
        dataset_root,
        manifest_path=manifest,
        output_root=output_root,
        resume_from_predictions=True,
        cuda_available=lambda: False,
        yolo_factory=reject_yolo_creation,
        feature_provider=lambda record: torch.zeros(11),
    )

    assert plan.test_used is False
    assert len(_FakeYolo.created) == detector_count
    assert sha256(prediction_path.read_bytes()).hexdigest() == prediction_sha256
    assert (output_root / "decision_v2_evidence.jsonl").is_file()
    assert (output_root / "decision_v2_candidate" / "model.pth").is_file()
    report = json.loads((output_root / "run_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "candidate_not_promoted"
    assert report["test_used"] is False


def test_resume_rejects_prediction_fold_that_differs_from_plan(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    dataset_root, manifest = _write_execution_fixture(tmp_path)
    output_root = tmp_path / "fold-drift-run"
    run_decision_v2_experiment(
        dataset_root,
        manifest_path=manifest,
        output_root=output_root,
        device="0",
        epochs=1,
        execute=True,
        cuda_available=lambda: True,
        yolo_factory=_FakeYolo,
        feature_provider=lambda record: torch.zeros(11),
    )
    prediction_path = output_root / "detector_predictions.jsonl"
    rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]
    train_row = next(row for row in rows if row["split"] == "train")
    train_row["fold_id"] = "fold_99"
    prediction_path.write_text(
        "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    for file_path in (
        output_root / "decision_v2_evidence.jsonl",
        output_root / "decision_v2_evidence.report.json",
        output_root / "decision_v2_candidate.yaml",
        output_root / "run_report.json",
    ):
        file_path.unlink()
    shutil.rmtree(output_root / "decision_v2_candidate")

    with pytest.raises(DecisionV2OofError, match="prediction assignment does not match OOF plan"):
        run_decision_v2_experiment(
            dataset_root,
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
            feature_provider=lambda record: torch.zeros(11),
        )


@pytest.mark.parametrize(
    ("field", "bad_value"),
    (
        ("model_id", "det_ir_fold_99"),
        ("model_version", "forged_version"),
        ("training_manifest_sha256", "0" * 64),
        ("model_sha256", "0" * 64),
    ),
)
def test_resume_rejects_prediction_provenance_that_differs_from_job_artifacts(
    tmp_path: Path,
    field: str,
    bad_value: str,
) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    dataset_root, manifest = _write_execution_fixture(tmp_path)
    output_root = tmp_path / f"provenance-drift-{field}"
    run_decision_v2_experiment(
        dataset_root,
        manifest_path=manifest,
        output_root=output_root,
        device="0",
        epochs=1,
        execute=True,
        cuda_available=lambda: True,
        yolo_factory=_FakeYolo,
        feature_provider=lambda record: torch.zeros(11),
    )
    prediction_path = output_root / "detector_predictions.jsonl"
    rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]
    target_fold = next(row["fold_id"] for row in rows if row["split"] == "train")
    for row in rows:
        if row["fold_id"] == target_fold:
            row["candidate_provenance"]["det_ir"][field] = bad_value
    prediction_path.write_text(
        "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    for file_path in (
        output_root / "decision_v2_evidence.jsonl",
        output_root / "decision_v2_evidence.report.json",
        output_root / "decision_v2_candidate.yaml",
        output_root / "run_report.json",
    ):
        file_path.unlink()
    shutil.rmtree(output_root / "decision_v2_candidate")

    with pytest.raises(DecisionV2OofError, match="prediction provenance does not match OOF job"):
        run_decision_v2_experiment(
            dataset_root,
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
            feature_provider=lambda record: torch.zeros(11),
        )


def test_resume_rejects_hardlinked_output_without_changing_predictions(tmp_path: Path) -> None:
    from tools.run_decision_v2_experiment import DecisionV2OofError, run_decision_v2_experiment

    dataset_root, manifest = _write_execution_fixture(tmp_path)
    output_root = tmp_path / "linked-run"
    run_decision_v2_experiment(
        dataset_root,
        manifest_path=manifest,
        output_root=output_root,
        device="0",
        epochs=1,
        execute=True,
        cuda_available=lambda: True,
        yolo_factory=_FakeYolo,
        feature_provider=lambda record: torch.zeros(11),
    )
    prediction_path = output_root / "detector_predictions.jsonl"
    prediction_sha256 = sha256(prediction_path.read_bytes()).hexdigest()
    evidence_path = output_root / "decision_v2_evidence.jsonl"
    evidence_path.unlink()
    os.link(prediction_path, evidence_path)
    for file_path in (
        output_root / "decision_v2_evidence.report.json",
        output_root / "decision_v2_candidate.yaml",
        output_root / "run_report.json",
    ):
        file_path.unlink()
    shutil.rmtree(output_root / "decision_v2_candidate")

    with pytest.raises(DecisionV2OofError, match="linked output"):
        run_decision_v2_experiment(
            dataset_root,
            manifest_path=manifest,
            output_root=output_root,
            resume_from_predictions=True,
            feature_provider=lambda record: torch.zeros(11),
        )

    assert sha256(prediction_path.read_bytes()).hexdigest() == prediction_sha256


def test_cli_resume_reports_completed_run_without_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import tools.run_decision_v2_experiment as runner

    output_root = tmp_path / "run"
    output_root.mkdir()
    (output_root / "run_report.json").write_text(
        json.dumps({"status": "candidate_not_promoted"}, allow_nan=False),
        encoding="utf-8",
    )
    received: dict[str, object] = {}

    class FakePlan:
        def __init__(self, root: Path) -> None:
            self.output_root = root

        def summary(self) -> dict[str, object]:
            return {"status": "dry_run_ready", "output_root": str(self.output_root)}

    def fake_run(dataset_root, **kwargs):
        received["dataset_root"] = dataset_root
        received.update(kwargs)
        return FakePlan(output_root)

    monkeypatch.setattr(runner, "run_decision_v2_experiment", fake_run)

    assert runner.main(
        [
            "--dataset",
            str(tmp_path / "dataset"),
            "--output",
            str(output_root),
            "--resume-from-predictions",
        ]
    ) == 0

    assert received["resume_from_predictions"] is True
    assert received["execute"] is False
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_report"] == str(output_root / "run_report.json")


def test_cli_resume_is_mutually_exclusive_with_execute(tmp_path: Path) -> None:
    import tools.run_decision_v2_experiment as runner

    with pytest.raises(SystemExit) as exc_info:
        runner.main(
            [
                "--dataset",
                str(tmp_path / "dataset"),
                "--execute",
                "--resume-from-predictions",
            ]
        )

    assert exc_info.value.code == 2
