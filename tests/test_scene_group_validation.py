"""Development-only grouped validation tests for scene candidates."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> Path:
    fields = ["filename", "split", "group", "sensor_type", "scene_label"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _development_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for sensor, scene in (("IR", "air"), ("IR", "sea")):
        for group in range(3):
            rows.append(
                {
                    "filename": f"{sensor.lower()}_{scene}_{group}_a.png",
                    "split": "train" if group != 1 else "val",
                    "group": str(group),
                    "sensor_type": sensor,
                    "scene_label": scene,
                }
            )
            rows.append(
                {
                    "filename": f"{sensor.lower()}_{scene}_{group}_b.png",
                    "split": "train" if group != 1 else "val",
                    "group": str(group),
                    "sensor_type": sensor,
                    "scene_label": scene,
                }
            )
    rows.append(
        {
            "filename": "sar_forest_test.png",
            "split": "test",
            "group": "0",
            "sensor_type": "SAR",
            "scene_label": "forest",
        }
    )
    return rows


def test_group_folds_cover_development_rows_without_consuming_test(tmp_path: Path) -> None:
    from scene_understanding.group_validation import build_development_group_folds

    rows = _development_rows()
    manifest = _write_manifest(tmp_path / "split_manifest.csv", rows)

    folds = build_development_group_folds(manifest, fold_count=3, seed=20260705)

    development = {row["filename"] for row in rows if row["split"] in {"train", "val"}}
    test = {row["filename"] for row in rows if row["split"] == "test"}
    validation = set().union(*(set(fold.validation_filenames) for fold in folds))
    consumed = set().union(
        *(set(fold.training_filenames) | set(fold.validation_filenames) for fold in folds)
    )
    assert len(folds) == 3
    assert validation == development
    assert consumed == development
    assert test.isdisjoint(consumed)
    for fold in folds:
        assert set(fold.training_filenames).isdisjoint(fold.validation_filenames)


def test_group_folds_keep_repeated_numeric_groups_separate_by_stratum(tmp_path: Path) -> None:
    from scene_understanding.group_validation import build_development_group_folds

    rows = _development_rows()
    manifest = _write_manifest(tmp_path / "split_manifest.csv", rows)

    folds = build_development_group_folds(manifest, fold_count=3, seed=20260705)

    assigned = {
        group_key: fold.fold_index
        for fold in folds
        for group_key in fold.validation_group_keys
    }
    assert assigned[("IR", "air", "0")] in {0, 1, 2}
    assert assigned[("IR", "sea", "0")] in {0, 1, 2}
    assert set(assigned) == {
        ("IR", "air", str(group)) for group in range(3)
    } | {
        ("IR", "sea", str(group)) for group in range(3)
    }


def test_group_folds_are_deterministic_for_the_canonical_manifest() -> None:
    from scene_understanding.group_validation import build_development_group_folds

    manifest = REPOSITORY_ROOT / "docs" / "base_split_manifest.csv"

    first = build_development_group_folds(manifest, fold_count=3, seed=20260705)
    second = build_development_group_folds(manifest, fold_count=3, seed=20260705)
    test_filenames = {
        row["filename"]
        for row in csv.DictReader(manifest.open(encoding="utf-8", newline=""))
        if row["split"] == "test"
    }

    assert first == second
    assert len(first) == 3
    assert test_filenames.isdisjoint(
        set().union(
            *(set(fold.training_filenames) | set(fold.validation_filenames) for fold in first)
        )
    )
    expected_strata = {
        ("IR", "air"),
        ("IR", "forest"),
        ("IR", "sea"),
        ("IR", "urban"),
        ("SAR", "forest"),
        ("SAR", "sea"),
        ("SAR", "urban"),
    }
    assert sum(len(fold.validation_group_keys) for fold in first) == 77
    assert all(
        {(sensor, scene) for sensor, scene, _ in fold.validation_group_keys} == expected_strata
        for fold in first
    )


def test_group_folds_reject_a_composite_group_that_crosses_test_boundary(tmp_path: Path) -> None:
    from scene_understanding.group_validation import (
        GroupValidationError,
        build_development_group_folds,
    )

    rows = _development_rows()
    rows.append(
        {
            "filename": "ir_air_test_0.png",
            "split": "test",
            "group": "0",
            "sensor_type": "IR",
            "scene_label": "air",
        }
    )
    manifest = _write_manifest(tmp_path / "split_manifest.csv", rows)

    with pytest.raises(GroupValidationError, match="crosses development and test"):
        build_development_group_folds(manifest, fold_count=3)


def test_group_folds_reject_missing_fields_and_insufficient_stratum_groups(tmp_path: Path) -> None:
    from scene_understanding.group_validation import (
        GroupValidationError,
        build_development_group_folds,
    )

    missing = tmp_path / "missing.csv"
    missing.write_text("filename,split,sensor_type,scene_label\na.png,train,IR,air\n", encoding="utf-8")
    with pytest.raises(GroupValidationError, match="missing required fields"):
        build_development_group_folds(missing, fold_count=3)

    sparse = _write_manifest(
        tmp_path / "sparse.csv",
        [
            {
                "filename": "ir_air_0.png",
                "split": "train",
                "group": "0",
                "sensor_type": "IR",
                "scene_label": "air",
            }
        ],
    )
    with pytest.raises(GroupValidationError, match="at least 3 development groups"):
        build_development_group_folds(sparse, fold_count=3)
