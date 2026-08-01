"""Tests for the canonical sensor-specific YOLO view manifest contract."""

import csv
import hashlib
import os
from collections import Counter
from pathlib import Path

import pytest
import yaml
import tools.build_sensor_yolo_views as sensor_yolo_views

ROOT = Path(__file__).resolve().parents[1]

from tools.build_sensor_yolo_views import (  # noqa: E402
    EXPECTED_SENSOR_COUNTS,
    EXPECTED_TOTAL_COUNTS,
    _load_names,
    _read_canonical_manifest,
    _validate_fixed_counts,
    build_sensor_yolo_views,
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


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _make_fixed_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    dataset = tmp_path / "yolo_dataset"
    dataset.mkdir()
    (dataset / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(dataset.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "soldier", 1: "small_aircraft", 2: "warship", 3: "tank"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    rows: list[dict[str, str]] = []
    for sensor, split_counts in EXPECTED_SENSOR_COUNTS.items():
        for split, count in split_counts.items():
            image_dir = dataset / "images" / split
            label_dir = dataset / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for sequence in range(count):
                filename = f"{sensor.lower()}_r1_base_air_{sequence:06d}.png"
                image_bytes = f"image:{sensor}:{split}:{sequence}".encode("ascii")
                label_bytes = f"0 {sequence % 10} 0.5 0.25 0.125\n".encode("ascii")
                (image_dir / filename).write_bytes(image_bytes)
                (label_dir / f"{Path(filename).stem}.txt").write_bytes(label_bytes)
                rows.append(
                    {
                        "filename": filename,
                        "split": split,
                        "group": "r1_base_air",
                        "sensor_type": sensor,
                        "scene_label": "air",
                        "image_sha256": _sha256_bytes(image_bytes),
                        "label_sha256": _sha256_bytes(label_bytes),
                    }
                )

    manifest = dataset / "canonical.csv"
    _write_manifest(manifest, list(reversed(rows)))
    return dataset, manifest, dataset / "views"


def _generated_bytes(output: Path) -> dict[str, bytes]:
    return {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }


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
        ("filename", "image\u0085break.png", "plain filename"),
        ("filename", "image\u2028break.png", "plain filename"),
        ("filename", "image\u2029break.png", "plain filename"),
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


def test_builds_portable_pure_sensor_views(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)

    assert build_sensor_yolo_views(dataset, manifest, output) == EXPECTED_SENSOR_COUNTS

    generated = _generated_bytes(output)
    assert set(generated) == {
        f"{sensor}/{filename}"
        for sensor in ("ir", "sar")
        for filename in ("dataset.yaml", "train.txt", "val.txt", "test.txt")
    }
    expected_names = {0: "soldier", 1: "small_aircraft", 2: "warship", 3: "tank"}
    for sensor in ("ir", "sar"):
        view_dir = output / sensor
        assert yaml.safe_load((view_dir / "dataset.yaml").read_text(encoding="utf-8")) == {
            "train": "train.txt",
            "val": "val.txt",
            "test": "test.txt",
            "names": expected_names,
        }
        yaml_text = (view_dir / "dataset.yaml").read_text(encoding="utf-8")
        assert str(tmp_path) not in yaml_text
        assert "path:" not in yaml_text
        for split, count in EXPECTED_SENSOR_COUNTS[sensor.upper()].items():
            list_path = view_dir / f"{split}.txt"
            lines = list_path.read_text(encoding="utf-8").splitlines()
            assert len(lines) == count
            assert lines == sorted(lines)
            for line in lines:
                assert line.startswith(f"./../../images/{split}/{sensor}_")
                assert "\\" not in line
                assert str(tmp_path) not in line
                image_path = (list_path.parent / line).resolve()
                assert image_path.is_file()
                relative_parts = image_path.relative_to(dataset).parts
                label_path = dataset.joinpath(
                    *("labels" if part == "images" else part for part in relative_parts)
                ).with_suffix(".txt")
                assert label_path.is_file()
                assert label_path.stem == image_path.stem


def test_load_names_rejects_colliding_yaml_mapping_keys(tmp_path: Path) -> None:
    (tmp_path / "dataset.yaml").write_text(
        "names:\n  0: soldier\n  00: small_aircraft\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate mapping key"):
        _load_names(tmp_path)


def test_build_rejects_duplicate_canonical_stems_with_different_extensions(
    tmp_path: Path,
) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    duplicate = next(
        row
        for row in rows
        if row["sensor_type"] == "IR"
        and row["split"] == "train"
        and row["filename"].endswith("000001.png")
    )
    duplicate["filename"] = "ir_r1_base_air_000000.jpg"
    alternate_image = dataset / "images" / "train" / duplicate["filename"]
    alternate_image.write_bytes(b"alternate image with same label stem")
    duplicate["image_sha256"] = _sha256_bytes(alternate_image.read_bytes())
    shared_label = dataset / "labels" / "train" / "ir_r1_base_air_000000.txt"
    duplicate["label_sha256"] = _sha256_bytes(shared_label.read_bytes())
    _write_manifest(manifest, rows)

    with pytest.raises(ValueError, match="duplicate canonical stem"):
        build_sensor_yolo_views(dataset, manifest, output)
    assert not output.exists()


def test_build_escapes_unicode_yaml_names_without_changing_them(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    names = {0: "a\u0085b", 1: "small_aircraft", 2: "warship", 3: "tank"}
    (dataset / "dataset.yaml").write_text(
        yaml.safe_dump(
            {"path": str(dataset.resolve()), "names": names},
            allow_unicode=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    build_sensor_yolo_views(dataset, manifest, output)

    for sensor in ("ir", "sar"):
        generated = (output / sensor / "dataset.yaml").read_bytes()
        assert yaml.safe_load(generated) ["names"] == names
        assert b"\xc2\x85" not in generated


def test_staged_output_validation_rejects_extra_empty_directory(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    rendered = {
        f"{sensor}/{filename}": b"content"
        for sensor in ("ir", "sar")
        for filename in ("dataset.yaml", "train.txt", "val.txt", "test.txt")
    }
    for member, content in rendered.items():
        path = stage / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (stage / "unexpected").mkdir()

    with pytest.raises(ValueError, match="staged output tree"):
        sensor_yolo_views._validate_staged_output(stage, rendered)
