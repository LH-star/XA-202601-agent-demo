"""Tests for the canonical sensor-specific YOLO view manifest contract."""

import csv
import errno
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
import tools.build_sensor_yolo_views as sensor_yolo_views

ROOT = Path(__file__).resolve().parents[1]

from tools.build_sensor_yolo_views import (  # noqa: E402
    EXPECTED_SENSOR_COUNTS,
    EXPECTED_TOTAL_COUNTS,
    _build_sensor_yolo_views,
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


def test_data_pipeline_readme_documents_sensor_view_handoff() -> None:
    readme = (ROOT / "data_pipeline" / "README.md").read_text(encoding="utf-8")

    required_terms = (
        "python -m tools.build_sensor_yolo_views",
        "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "artifacts/yolo_dataset/views/sar/dataset.yaml",
        "380 / 77 / 83",
        "160 / 27 / 23",
        "不复制图像或标签",
        "#17",
        "#18",
        "完全一致",
        "不写入",
        "拒绝",
        "本地产物",
        "不提交",
        "staging",
        "保留",
    )

    missing = [term for term in required_terms if term not in readme]
    assert not missing, f"README is missing sensor-view handoff terms: {missing}"


@pytest.mark.parametrize(
    "command",
    [
        [sys.executable, "-m", "tools.build_sensor_yolo_views"],
        [sys.executable, str(ROOT / "tools" / "build_sensor_yolo_views.py")],
    ],
)
def test_sensor_yolo_views_cli_help_is_available(command: list[str]) -> None:
    result = subprocess.run(
        [*command, "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "usage:" in result.stdout.lower()


def test_sensor_yolo_views_cli_reports_runtime_errors_as_json(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.build_sensor_yolo_views",
            "--input",
            str(tmp_path / "missing-canonical-dataset"),
            "--manifest",
            str(tmp_path / "manifest.csv"),
            "--output",
            str(tmp_path / "views"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert result.stderr == ""
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert "canonical dataset directory is missing" in payload["error"]


def test_sensor_yolo_views_main_reports_success_as_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    counts = {"IR": {"train": 1, "val": 2, "test": 3}, "SAR": {"train": 4, "val": 5, "test": 6}}
    monkeypatch.setattr(sensor_yolo_views, "build_sensor_yolo_views", lambda *_: counts)
    output = str(tmp_path / "views")

    assert sensor_yolo_views.main(
        ["--input", str(tmp_path / "dataset"), "--manifest", str(tmp_path / "manifest.csv"), "--output", output]
    ) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "output": output, "counts": counts}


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


def _mark_processed(dataset: Path) -> None:
    (dataset / "augmentation_report.md").write_text(
        "# Augmentation Report\n\nMode: `denoise_light`\n", encoding="utf-8"
    )


def _generated_bytes(output: Path) -> dict[str, bytes]:
    return {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }


def _tree_snapshot(root: Path) -> dict[str, tuple[str, bytes | str]]:
    """Capture every member without following links, for atomicity assertions."""
    snapshot: dict[str, tuple[str, bytes | str]] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        status = path.lstat()
        if stat.S_ISDIR(status.st_mode):
            snapshot[relative] = ("directory", b"")
        elif stat.S_ISREG(status.st_mode):
            snapshot[relative] = ("file", path.read_bytes())
        elif stat.S_ISLNK(status.st_mode):
            snapshot[relative] = ("link", os.readlink(path))
        else:
            snapshot[relative] = ("other", b"")
    return snapshot


def _regular_file_identity(root: Path) -> dict[str, tuple[int, int]]:
    return {
        path.relative_to(root).as_posix(): (path.stat().st_ino, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


def _canonical_source_bytes(dataset: Path, manifest: Path) -> dict[str, bytes]:
    sources = {"canonical.csv": manifest.read_bytes()}
    for source_root in ("images", "labels"):
        for path in (dataset / source_root).rglob("*"):
            if path.is_file():
                sources[path.relative_to(dataset).as_posix()] = path.read_bytes()
    return sources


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


@pytest.mark.parametrize("use_copy", [False, True])
def test_public_build_accepts_frozen_manifest_or_identical_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_copy: bool
) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    authority = ROOT / "docs" / "base_split_manifest.csv"
    supplied = authority
    if use_copy:
        supplied = tmp_path / "canonical-copy.csv"
        supplied.write_bytes(authority.read_bytes())
    output = dataset / "views"
    expected = {sensor: dict(counts) for sensor, counts in EXPECTED_SENSOR_COUNTS.items()}
    calls: list[tuple[Path, Path, Path]] = []

    def synthetic_build(input_root: Path, manifest_path: Path, output_root: Path):
        calls.append((Path(input_root), Path(manifest_path), Path(output_root)))
        return expected

    monkeypatch.setattr(
        sensor_yolo_views, "_FROZEN_CANONICAL_MANIFEST", authority, raising=False
    )
    monkeypatch.setattr(
        sensor_yolo_views, "_build_sensor_yolo_views", synthetic_build, raising=False
    )

    assert build_sensor_yolo_views(dataset, supplied, output) == expected
    assert calls == [(dataset, supplied, output)]


def test_public_build_rejects_count_preserving_sensor_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, authority, output = _make_fixed_dataset(tmp_path)
    with authority.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ir_record = next(
        row for row in rows if row["split"] == "train" and row["sensor_type"] == "IR"
    )
    sar_record = next(
        row for row in rows if row["split"] == "train" and row["sensor_type"] == "SAR"
    )
    ir_record["sensor_type"], sar_record["sensor_type"] = (
        sar_record["sensor_type"],
        ir_record["sensor_type"],
    )
    altered = dataset / "altered.csv"
    _write_manifest(altered, rows)
    monkeypatch.setattr(
        sensor_yolo_views, "_FROZEN_CANONICAL_MANIFEST", authority, raising=False
    )

    with pytest.raises(ValueError, match="does not match frozen canonical manifest"):
        build_sensor_yolo_views(dataset, altered, output)

    assert not os.path.lexists(output)


def test_rendering_selects_sensor_from_metadata_not_filename() -> None:
    planned = [
        sensor_yolo_views.PlannedRecord(
            sensor_yolo_views.CanonicalRecord(
                "sar_named_but_ir.png", "train", "IR", "a" * 64, "b" * 64
            ),
            Path("sar_named_but_ir.png"),
            Path("sar_named_but_ir.txt"),
        ),
        sensor_yolo_views.PlannedRecord(
            sensor_yolo_views.CanonicalRecord(
                "ir_named_but_sar.png", "train", "SAR", "c" * 64, "d" * 64
            ),
            Path("ir_named_but_sar.png"),
            Path("ir_named_but_sar.txt"),
        ),
    ]

    rendered = sensor_yolo_views._render_view_files(planned, {0: "object"})

    assert rendered["ir/train.txt"] == b"./../../images/train/sar_named_but_ir.png\n"
    assert rendered["sar/train.txt"] == b"./../../images/train/ir_named_but_sar.png\n"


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

    assert _build_sensor_yolo_views(dataset, manifest, output) == EXPECTED_SENSOR_COUNTS

    generated = _generated_bytes(output)
    assert set(generated) == {
        f"{sensor}/{filename}"
        for sensor in ("ir", "sar")
        for filename in ("dataset.yaml", "train.txt", "val.txt", "test.txt")
    }
    expected_names = {0: "soldier", 1: "small_aircraft", 2: "warship", 3: "tank"}
    manifest_sensor_types = {
        (record.split, record.filename): record.sensor_type
        for record in _read_canonical_manifest(manifest)
    }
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
                assert line.startswith(f"./../../images/{split}/")
                assert "\\" not in line
                assert str(tmp_path) not in line
                assert manifest_sensor_types[(split, Path(line).name)] == sensor.upper()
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
        _build_sensor_yolo_views(dataset, manifest, output)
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

    _build_sensor_yolo_views(dataset, manifest, output)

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


def test_build_is_idempotent_without_rewriting_output_or_sources(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)

    _build_sensor_yolo_views(dataset, manifest, output)
    generated_before = _generated_bytes(output)
    identity_before = _regular_file_identity(output)
    sources_before = _canonical_source_bytes(dataset, manifest)

    assert _build_sensor_yolo_views(dataset, manifest, output) == EXPECTED_SENSOR_COUNTS

    assert _generated_bytes(output) == generated_before
    assert _regular_file_identity(output) == identity_before
    assert _canonical_source_bytes(dataset, manifest) == sources_before
    assert not list(dataset.glob(".views.staging-*"))


def test_existing_divergent_output_is_rejected_without_mutation(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _build_sensor_yolo_views(dataset, manifest, output)
    (output / "ir" / "train.txt").write_bytes(b"tampered\n")
    output_before = _tree_snapshot(output)
    sources_before = _canonical_source_bytes(dataset, manifest)

    with pytest.raises(ValueError, match="existing output differs"):
        _build_sensor_yolo_views(dataset, manifest, output)

    assert _tree_snapshot(output) == output_before
    assert _canonical_source_bytes(dataset, manifest) == sources_before


@pytest.mark.parametrize(
    ("member", "expected_message"),
    [
        ("images/train/ir_r1_base_air_000000.png", "canonical image hash mismatch"),
        ("labels/train/ir_r1_base_air_000000.txt", "canonical label hash mismatch"),
    ],
)
def test_build_rejects_tampered_canonical_member_before_publication(
    tmp_path: Path, member: str, expected_message: str
) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    (dataset / member).write_bytes(b"tampered canonical member")

    with pytest.raises(ValueError, match=expected_message):
        _build_sensor_yolo_views(dataset, manifest, output)

    assert not os.path.lexists(output)


def test_processed_dataset_allows_changed_image_bytes_with_augmentation_report(
    tmp_path: Path,
) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _mark_processed(dataset)
    (dataset / "images" / "train" / "ir_r1_base_air_000000.png").write_bytes(
        b"processed image"
    )

    assert _build_sensor_yolo_views(dataset, manifest, output) == EXPECTED_SENSOR_COUNTS


def test_undocumented_changed_image_is_rejected(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    (dataset / "images" / "train" / "ir_r1_base_air_000000.png").write_bytes(
        b"changed image"
    )

    with pytest.raises(ValueError, match="canonical image hash mismatch"):
        _build_sensor_yolo_views(dataset, manifest, output)


def test_processed_dataset_rejects_changed_label(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _mark_processed(dataset)
    (dataset / "labels" / "train" / "ir_r1_base_air_000000.txt").write_bytes(
        b"changed label"
    )

    with pytest.raises(ValueError, match="canonical label hash mismatch"):
        _build_sensor_yolo_views(dataset, manifest, output)


def test_build_rejects_missing_canonical_label_before_publication(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    (dataset / "labels" / "train" / "ir_r1_base_air_000000.txt").unlink()

    with pytest.raises(ValueError, match="canonical label is missing"):
        _build_sensor_yolo_views(dataset, manifest, output)

    assert not os.path.lexists(output)


@pytest.mark.parametrize(
    ("output_factory", "expected_message"),
    [
        (lambda dataset, tmp_path: tmp_path / "outside" / "views", "direct child"),
        (lambda dataset, tmp_path: dataset / "images", "reserved or invalid"),
        (lambda dataset, tmp_path: dataset / "labels", "reserved or invalid"),
    ],
)
def test_build_rejects_unsafe_output_location_before_publication(
    tmp_path: Path, output_factory, expected_message: str
) -> None:
    dataset, manifest, _ = _make_fixed_dataset(tmp_path)
    output = output_factory(dataset, tmp_path)
    if output.name not in {"images", "labels"}:
        output.parent.mkdir(parents=True)
    sources_before = _canonical_source_bytes(dataset, manifest)

    with pytest.raises(ValueError, match=expected_message):
        _build_sensor_yolo_views(dataset, manifest, output)

    assert _canonical_source_bytes(dataset, manifest) == sources_before
    if output.name not in {"images", "labels"}:
        assert not os.path.lexists(output)


@pytest.mark.parametrize("extra_member", ["unexpected.bin", "unexpected"])
def test_existing_output_with_extra_member_is_rejected_without_mutation(
    tmp_path: Path, extra_member: str
) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _build_sensor_yolo_views(dataset, manifest, output)
    extra_path = output / extra_member
    if extra_path.suffix:
        extra_path.write_bytes(b"unexpected")
    else:
        extra_path.mkdir()
    output_before = _tree_snapshot(output)

    with pytest.raises(ValueError, match="existing output differs"):
        _build_sensor_yolo_views(dataset, manifest, output)

    assert _tree_snapshot(output) == output_before


def test_existing_output_link_member_is_rejected_without_mutation(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _build_sensor_yolo_views(dataset, manifest, output)
    link = output / "ir" / "unexpected-link"
    try:
        link.symlink_to(output / "ir" / "train.txt")
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    output_before = _tree_snapshot(output)

    with pytest.raises(ValueError, match="existing output differs"):
        _build_sensor_yolo_views(dataset, manifest, output)

    assert _tree_snapshot(output) == output_before


def test_existing_output_rejects_member_replaced_by_link_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _build_sensor_yolo_views(dataset, manifest, output)
    target = output / "ir" / "train.txt"
    replacement = tmp_path / "replacement.txt"
    replacement.write_bytes(target.read_bytes())
    original_read_bytes = Path.read_bytes
    swapped = False

    def swap_target_for_link(path: Path) -> bytes:
        nonlocal swapped
        if path == target and not swapped:
            swapped = True
            target.unlink()
            try:
                target.symlink_to(replacement)
            except OSError as exc:
                pytest.skip(f"symlink creation is unavailable: {exc}")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", swap_target_for_link)

    with pytest.raises(ValueError, match="existing output differs"):
        _build_sensor_yolo_views(dataset, manifest, output)


@pytest.mark.parametrize("relative_directory", ["ir", "."])
def test_existing_output_rejects_directory_replaced_during_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative_directory: str
) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _build_sensor_yolo_views(dataset, manifest, output)
    target = output / relative_directory
    replacement = tmp_path / f"replacement-{relative_directory.replace('.', 'root')}"
    parked = tmp_path / f"parked-{relative_directory.replace('.', 'root')}"
    shutil.copytree(target, replacement)
    original_scandir = os.scandir
    swapped = False

    def swap_directory_before_scanning(path: str | bytes | os.PathLike[str]):
        nonlocal swapped
        if Path(path) == target and not swapped:
            swapped = True
            target.replace(parked)
            replacement.replace(target)
        return original_scandir(path)

    monkeypatch.setattr(sensor_yolo_views.os, "scandir", swap_directory_before_scanning)

    with pytest.raises(ValueError, match="existing output differs"):
        _build_sensor_yolo_views(dataset, manifest, output)


def test_staging_failure_preserves_owned_directory_and_reports_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "views"
    rendered = {
        f"{sensor}/{filename}": b"content"
        for sensor in ("ir", "sar")
        for filename in ("dataset.yaml", "train.txt", "val.txt", "test.txt")
    }
    stage_path: Path | None = None

    def fail_with_owned_stage(stage: Path, _: dict[str, bytes]) -> None:
        nonlocal stage_path
        stage_path = stage
        raise RuntimeError("forced staging failure")

    monkeypatch.setattr(sensor_yolo_views, "_validate_staged_output", fail_with_owned_stage)

    with pytest.raises(RuntimeError, match="forced staging failure") as error:
        sensor_yolo_views._write_new_output(output, rendered)

    assert stage_path is not None
    assert stage_path.is_dir()
    assert not output.exists()
    assert any(
        "staging preserved for inspection" in note
        for note in getattr(error.value, "__notes__", ())
    )


def test_staging_failure_never_reaches_recursive_delete_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "views"
    rendered = {
        f"{sensor}/{filename}": b"content"
        for sensor in ("ir", "sar")
        for filename in ("dataset.yaml", "train.txt", "val.txt", "test.txt")
    }
    stage_path: Path | None = None
    foreign_deleted = False

    def fail_with_owned_stage(stage: Path, _: dict[str, bytes]) -> None:
        nonlocal stage_path
        stage_path = stage
        raise RuntimeError("forced staging failure")

    def replace_stage_at_recursive_delete(path: Path) -> None:
        nonlocal foreign_deleted
        assert stage_path is not None
        assert path == stage_path
        owned_stage = tmp_path / "owned-stage"
        path.replace(owned_stage)
        path.mkdir()
        foreign_file = path / "foreign.txt"
        foreign_file.write_text("do not delete", encoding="utf-8")
        shutil.rmtree(path)
        foreign_deleted = not foreign_file.exists()

    monkeypatch.setattr(sensor_yolo_views, "_validate_staged_output", fail_with_owned_stage)
    monkeypatch.setattr(
        sensor_yolo_views,
        "shutil",
        SimpleNamespace(rmtree=replace_stage_at_recursive_delete),
        raising=False,
    )

    with pytest.raises(RuntimeError, match="forced staging failure"):
        sensor_yolo_views._write_new_output(output, rendered)

    assert not foreign_deleted
    assert stage_path is not None
    assert stage_path.is_dir()
    assert not output.exists()


def test_staging_recovery_falls_back_when_add_note_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Python310ValueError(ValueError):
        add_note = None

    output = tmp_path / "views"
    rendered = {
        f"{sensor}/{filename}": b"content"
        for sensor in ("ir", "sar")
        for filename in ("dataset.yaml", "train.txt", "val.txt", "test.txt")
    }
    stage_path: Path | None = None

    def fail_without_add_note(stage: Path, _: dict[str, bytes]) -> None:
        nonlocal stage_path
        stage_path = stage
        raise Python310ValueError("legacy primary failure")

    monkeypatch.setattr(sensor_yolo_views, "_validate_staged_output", fail_without_add_note)

    with pytest.raises(OSError, match="legacy primary failure") as error:
        sensor_yolo_views._write_new_output(output, rendered)

    assert stage_path is not None
    assert f"staging preserved for inspection: {stage_path}" in str(error.value)
    assert isinstance(error.value.__cause__, Python310ValueError)
    assert stage_path.is_dir()
    assert not output.exists()


def test_linux_exclusive_publication_rejects_missing_renameat2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class LibcWithoutRenameat2:
        pass

    stage = tmp_path / "stage"
    output = tmp_path / "views"
    stage.mkdir()
    monkeypatch.setattr(
        sensor_yolo_views,
        "os",
        SimpleNamespace(name="posix", fsencode=os.fsencode, strerror=os.strerror),
    )
    monkeypatch.setattr(sensor_yolo_views, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        sensor_yolo_views,
        "ctypes",
        SimpleNamespace(CDLL=lambda *_args, **_kwargs: LibcWithoutRenameat2()),
    )

    with pytest.raises(OSError, match="exclusive directory publication is unavailable") as error:
        sensor_yolo_views._rename_staged_output(stage, output)

    assert error.value.errno == errno.ENOTSUP
    assert stage.is_dir()
    assert not output.exists()
