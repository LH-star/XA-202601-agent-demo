"""Tests for materialising the official R2 incremental training release."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest
from PIL import Image

from incremental.official_round import prepare_official_incremental_round


OFFICIAL_CLASSES = (
    "soldier",
    "small_aircraft",
    "warship",
    "tank",
    "patrol_boat",
    "armored_vehicle",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_official_source(
    tmp_path: Path,
    *,
    classes: tuple[str, ...] = OFFICIAL_CLASSES,
    samples: tuple[tuple[str, str], ...] = (
        ("ir_r2_inc_sea_000001", "2 0.50 0.50 0.10 0.10\n4 0.25 0.25 0.20 0.20\n"),
        ("sar_r2_inc_urban_000001", "3 0.50 0.50 0.10 0.10\n5 0.25 0.25 0.20 0.20\n"),
    ),
) -> Path:
    source = tmp_path / "datasets_r2_inc_train"
    source.mkdir()
    (source / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    for index, (stem, label) in enumerate(samples):
        Image.new("L", (640, 512), color=index).save(source / f"{stem}.png")
        (source / f"{stem}.txt").write_text(label, encoding="utf-8")
    return source


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_prepare_round_one_creates_sensor_manifests_and_complete_views(tmp_path: Path) -> None:
    source = _write_official_source(tmp_path)
    source_label = source / "ir_r2_inc_sea_000001.txt"
    source_hash = _sha256(source_label)

    result = prepare_official_incremental_round(
        source,
        tmp_path / "artifacts" / "incremental_round_1",
        expected_counts={"total": 2, "IR": 1, "SAR": 1},
    )

    assert result["total_images"] == 2
    assert result["by_sensor"] == {"IR": 1, "SAR": 1}
    assert result["issue_count"] == 0
    assert _sha256(source_label) == source_hash

    ir_manifest = Path(result["sensor_manifests"]["IR"])
    sar_manifest = Path(result["sensor_manifests"]["SAR"])
    assert len(_rows(ir_manifest)) == 1
    assert len(_rows(sar_manifest)) == 1
    ir_row = _rows(ir_manifest)[0]
    assert ir_row["split"] == "incremental"
    assert ir_row["stage"] == "incremental_round_1"
    assert ir_row["sensor_type"] == "IR"
    assert ir_row["class_ids"] == "2|4"

    filtered_label = ir_manifest.parent / ir_row["label_path"]
    assert filtered_label.read_bytes() == source_label.read_bytes()


@pytest.mark.parametrize(
    "classes",
    (
        ("bad_soldier", "small_aircraft", "warship", "tank", "patrol_boat", "armored_vehicle"),
        ("soldier", "small_aircraft", "warship", "tank", "patrol_boat"),
    ),
)
def test_prepare_round_one_rejects_incompatible_official_classes(
    tmp_path: Path,
    classes: tuple[str, ...],
) -> None:
    source = _write_official_source(tmp_path, classes=classes)

    with pytest.raises(ValueError, match="canonical|0..5"):
        prepare_official_incremental_round(source, tmp_path / "out")


def test_prepare_round_one_includes_old_only_r2_images(tmp_path: Path) -> None:
    source = _write_official_source(
        tmp_path,
        samples=(("ir_r2_inc_sea_000001", "2 0.50 0.50 0.10 0.10\n"),),
    )

    result = prepare_official_incremental_round(
        source, tmp_path / "out", expected_counts={"total": 1, "IR": 1, "SAR": 0},
    )
    manifest = Path(result["sensor_manifests"]["IR"])
    row = _rows(manifest)[0]
    assert row["class_ids"] == "2"
    assert (manifest.parent / row["label_path"]).read_bytes() == (source / "ir_r2_inc_sea_000001.txt").read_bytes()


def test_prepare_round_one_rejects_unexpected_sensor_counts(tmp_path: Path) -> None:
    source = _write_official_source(tmp_path)

    with pytest.raises(ValueError, match="sensor counts"):
        prepare_official_incremental_round(
            source,
            tmp_path / "out",
            expected_counts={"total": 2, "IR": 2, "SAR": 0},
        )


def test_prepare_round_one_refuses_existing_output_without_mutation(tmp_path: Path) -> None:
    source = _write_official_source(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    existing = output / "previous.txt"
    existing.write_bytes(b"previous-run")
    with pytest.raises(ValueError, match="already contain data"):
        prepare_official_incremental_round(source, output)
    assert existing.read_bytes() == b"previous-run"
