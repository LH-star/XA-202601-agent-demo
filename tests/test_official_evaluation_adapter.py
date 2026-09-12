from __future__ import annotations

import hashlib
from pathlib import Path

import pytest


def _write_labels(directory: Path, rows: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for stem, content in rows.items():
        (directory / f"{stem}.txt").write_text(content, encoding="utf-8")


def test_validate_prediction_directory_requires_exact_flat_file_set(tmp_path: Path) -> None:
    from deployment.official_evaluation import OfficialEvaluationError, validate_prediction_directory

    predictions = tmp_path / "predictions"
    _write_labels(predictions, {"frame_a": "0 0.5 0.5 0.2 0.2 0.9\n"})

    with pytest.raises(OfficialEvaluationError, match="missing prediction files"):
        validate_prediction_directory(predictions, expected_stems={"frame_a", "frame_b"}, class_count=6)


def test_validate_prediction_directory_rejects_nested_or_invalid_yolo_rows(tmp_path: Path) -> None:
    from deployment.official_evaluation import OfficialEvaluationError, validate_prediction_directory

    predictions = tmp_path / "predictions"
    _write_labels(predictions, {"frame_a": "6 0.5 0.5 0.2 0.2 0.9\n"})
    nested = predictions / "nested"
    nested.mkdir()
    (nested / "frame_b.txt").write_text("0 0.5 0.5 0.2 0.2 0.9\n", encoding="utf-8")

    with pytest.raises(OfficialEvaluationError, match="nested"):
        validate_prediction_directory(predictions, expected_stems={"frame_a"}, class_count=6)

    (nested / "frame_b.txt").unlink()
    with pytest.raises(OfficialEvaluationError, match=r"outside \[0, 5\]"):
        validate_prediction_directory(predictions, expected_stems={"frame_a"}, class_count=6)


def test_evaluate_official_submission_invokes_verified_external_algorithm(tmp_path: Path) -> None:
    from deployment.official_evaluation import evaluate_official_submission

    evaluator = tmp_path / "evaluate_tzb.py"
    evaluator.write_text(
        "def evaluate_all(**kwargs):\n"
        "    return {'base_map50': 0.8, 'fps': kwargs['fps'], 'old_classes': list(kwargs['old_classes'])}\n",
        encoding="utf-8",
    )
    expected_hash = hashlib.sha256(evaluator.read_bytes()).hexdigest()
    base_gt = tmp_path / "base_gt"
    incremental_gt = tmp_path / "incremental_gt"
    old_base = tmp_path / "old_base"
    new_base = tmp_path / "new_base"
    new_incremental = tmp_path / "new_incremental"
    _write_labels(base_gt, {"base": "0 0.5 0.5 0.2 0.2\n"})
    _write_labels(incremental_gt, {"incremental": "4 0.5 0.5 0.2 0.2\n"})
    _write_labels(old_base, {"base": "0 0.5 0.5 0.2 0.2 0.9\n"})
    _write_labels(new_base, {"base": "0 0.5 0.5 0.2 0.2 0.9\n"})
    _write_labels(new_incremental, {"incremental": "4 0.5 0.5 0.2 0.2 0.9\n"})

    report = evaluate_official_submission(
        official_script=evaluator,
        expected_script_sha256=expected_hash,
        base_gt_dir=base_gt,
        old_base_predictions=old_base,
        new_base_predictions=new_base,
        incremental_gt_dir=incremental_gt,
        new_incremental_predictions=new_incremental,
        names=("soldier", "small_aircraft", "warship", "tank", "patrol_boat", "armored_vehicle"),
        old_classes=(0, 1, 2, 3),
        new_classes=(4, 5),
        fps=None,
    )

    assert report["official_script"]["sha256"] == expected_hash
    assert report["result"] == {"base_map50": 0.8, "fps": None, "old_classes": [0, 1, 2, 3]}
    assert report["prediction_inventories"]["new_incremental"]["file_count"] == 1
