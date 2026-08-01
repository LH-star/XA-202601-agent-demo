"""Tests for the canonical sensor-specific YOLO view manifest contract."""

import csv
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from tools.build_sensor_yolo_views import (  # noqa: E402
    EXPECTED_SENSOR_COUNTS,
    EXPECTED_TOTAL_COUNTS,
    _read_canonical_manifest,
    _validate_fixed_counts,
)


FIELDS = (
    "filename",
    "split",
    "group",
    "sensor_type",
    "scene_label",
    "image_sha256",
    "label_sha256",
)


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "filename": "sample.png",
        "split": "train",
        "group": "group-1",
        "sensor_type": "IR",
        "scene_label": "scene-a",
        "image_sha256": "a" * 64,
        "label_sha256": "b" * 64,
    }
    row.update(overrides)
    return row


def test_base_manifest_has_expected_fixed_sensor_counts() -> None:
    records = _read_canonical_manifest(ROOT / "docs" / "base_split_manifest.csv")

    _validate_fixed_counts(records)

    assert Counter(record.split for record in records) == {
        "train": 540,
        "val": 104,
        "test": 106,
    }
    assert Counter((record.sensor_type, record.split) for record in records) == {
        ("IR", "train"): 380,
        ("IR", "val"): 77,
        ("IR", "test"): 83,
        ("SAR", "train"): 160,
        ("SAR", "val"): 27,
        ("SAR", "test"): 23,
    }
    assert EXPECTED_TOTAL_COUNTS == {"train": 540, "val": 104, "test": 106}
    assert EXPECTED_SENSOR_COUNTS == {
        "IR": {"train": 380, "val": 77, "test": 83},
        "SAR": {"train": 160, "val": 27, "test": 23},
    }
    with pytest.raises(ValueError, match="fixed total counts mismatch"):
        _validate_fixed_counts(records[:-1])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("split", "dev", "invalid split"),
        ("sensor_type", "RGB", "invalid sensor_type"),
        ("filename", "../escape.png", "plain filename"),
        ("filename", "C:evil.png", "plain filename"),
        ("filename", "image.png:stream", "plain filename"),
        ("image_sha256", "not-a-hash", "image_sha256"),
    ],
)
def test_read_manifest_rejects_invalid_identity(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    manifest = tmp_path / "canonical.csv"
    _write_manifest(manifest, [_row(**{field: value})])

    with pytest.raises(ValueError, match=message):
        _read_canonical_manifest(manifest)


def test_read_manifest_rejects_duplicate_filename_within_split(tmp_path: Path) -> None:
    manifest = tmp_path / "canonical.csv"
    _write_manifest(manifest, [_row(), _row(filename="SAMPLE.PNG")])

    with pytest.raises(ValueError, match="duplicate canonical filename"):
        _read_canonical_manifest(manifest)


def test_read_manifest_rejects_duplicate_header(tmp_path: Path) -> None:
    manifest = tmp_path / "canonical.csv"
    manifest.write_text(
        ",".join(("filename", "filename", *FIELDS[1:]))
        + "\n"
        + ",".join(
            [
                "sample.png",
                "sample.png",
                "train",
                "group-1",
                "IR",
                "scene-a",
                "a" * 64,
                "b" * 64,
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="expected manifest fields"):
        _read_canonical_manifest(manifest)


def test_read_manifest_rejects_extra_data_column(tmp_path: Path) -> None:
    manifest = tmp_path / "canonical.csv"
    manifest.write_text(
        ",".join(FIELDS) + "\n" + ",".join(_row()[field] for field in FIELDS) + ",extra\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unexpected extra data"):
        _read_canonical_manifest(manifest)


def test_read_manifest_rejects_missing_data_column(tmp_path: Path) -> None:
    manifest = tmp_path / "canonical.csv"
    manifest.write_text(
        ",".join(FIELDS) + "\n" + ",".join(_row()[field] for field in FIELDS[:-1]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing required field"):
        _read_canonical_manifest(manifest)
