import csv
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import tools.prepare_yolo_dataset as prepare_yolo_dataset
from tools.prepare_yolo_dataset import (
    DatasetRecord,
    materialize_dataset,
    split_records,
    split_records_from_manifest,
)


def make_records(tmp_path: Path) -> list[DatasetRecord]:
    records = []
    for sensor, scene in (("ir", "air"), ("sar", "sea")):
        for index in range(20):
            stem = f"{sensor}_r1_base_{scene}_{index:06d}"
            image = tmp_path / f"{stem}.png"
            label = tmp_path / f"{stem}.txt"
            Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(image)
            label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            records.append(DatasetRecord(stem, image, label, sensor, scene, index))
    return records


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_canonical_manifest(path: Path, split, group_span: int) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "split", "group", "sensor_type", "scene_label", "image_sha256", "label_sha256"
        ])
        writer.writeheader()
        for split_name, records in (("train", split.train), ("val", split.val), ("test", split.test)):
            for record in records:
                writer.writerow({
                    "filename": record.image.name,
                    "split": split_name,
                    "group": record.numeric_id // group_span,
                    "sensor_type": record.sensor.upper(),
                    "scene_label": record.scene,
                    "image_sha256": file_sha256(record.image),
                    "label_sha256": file_sha256(record.label),
                })


def test_grouped_split_is_deterministic_and_disjoint(tmp_path: Path):
    records = make_records(tmp_path)

    first = split_records(records, seed=20260705, group_span=5)
    second = split_records(records, seed=20260705, group_span=5)

    assert first == second
    split_stems = [{record.stem for record in values} for values in (first.train, first.val, first.test)]
    assert split_stems[0].isdisjoint(split_stems[1])
    assert split_stems[0].isdisjoint(split_stems[2])
    assert split_stems[1].isdisjoint(split_stems[2])
    group_sets = [
        {(record.sensor, record.scene, record.numeric_id // 5) for record in values}
        for values in (first.train, first.val, first.test)
    ]
    assert group_sets[0].isdisjoint(group_sets[1])
    assert group_sets[0].isdisjoint(group_sets[2])
    assert group_sets[1].isdisjoint(group_sets[2])


def test_materialize_writes_yolo_tree_and_manifest(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "classes.txt").write_text("soldier\n", encoding="utf-8")
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"

    manifest = materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert (output / "dataset.yaml").is_file()
    assert (output / "split_manifest.json").is_file()
    assert manifest["counts"]["train"] == len(split.train)
    for name, values in (("train", split.train), ("val", split.val), ("test", split.test)):
        assert len(list((output / "images" / name).glob("*.png"))) == len(values)
        assert len(list((output / "labels" / name).glob("*.txt"))) == len(values)


def test_materialized_files_are_independent_copies(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    record = split.train[0]
    source_image_hash = file_sha256(record.image)
    source_label_hash = file_sha256(record.label)

    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)
    image_target = output / "images" / "train" / record.image.name
    label_target = output / "labels" / "train" / record.label.name
    image_target.write_bytes(b"changed materialized image")
    label_target.write_bytes(b"changed materialized label")

    assert file_sha256(record.image) == source_image_hash
    assert file_sha256(record.label) == source_label_hash


def test_materialize_rejects_existing_destination_with_hash_mismatch(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    record = split.train[0]
    stale = output / "images" / "train" / record.image.name
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale image content")

    with pytest.raises(ValueError, match="hash mismatch") as exc_info:
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert str(stale) in str(exc_info.value)
    assert not (output / "dataset.yaml").exists()
    assert not (output / "split_manifest.json").exists()
    assert not (output / "split_manifest.csv").exists()


def test_materialize_verifies_matching_existing_destinations_and_metadata(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    manifest = materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    file_count = 2 * sum(len(values) for values in (split.train, split.val, split.test))
    assert manifest["materialization"] == {"verified": file_count}
    assert manifest["counts"] == {
        "train": len(split.train),
        "val": len(split.val),
        "test": len(split.test),
    }
    written_manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    assert written_manifest == manifest


@pytest.mark.parametrize("target_kind", ["image", "label"])
def test_materialize_migrates_legacy_hard_links_to_independent_copies(
    tmp_path: Path,
    target_kind: str,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    record = split.train[0]
    source_file = getattr(record, target_kind)
    destination = output / f"{target_kind}s" / "train" / source_file.name
    destination.parent.mkdir(parents=True)
    try:
        os.link(source_file, destination)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"hard links are not supported on this platform: {exc}")
    assert source_file.samefile(destination)
    source_hash = file_sha256(source_file)

    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)
    same_file_after_materialization = source_file.samefile(destination)
    destination.write_bytes(b"changed migrated destination")

    assert not same_file_after_materialization
    assert file_sha256(source_file) == source_hash


def test_failed_rerun_invalidates_prior_success_metadata(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)
    record = split.train[0]
    target = output / "images" / "train" / record.image.name
    target.write_bytes(b"corrupt materialized image")

    with pytest.raises(ValueError, match="hash mismatch"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


def test_materialize_rejects_non_file_success_metadata(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    invalid_metadata = output / "dataset.yaml"
    invalid_metadata.mkdir(parents=True)

    with pytest.raises(ValueError, match="metadata.*regular file"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert invalid_metadata.is_dir()


def test_reparse_detection_helper_honors_windows_file_attribute():
    helper = getattr(prepare_yolo_dataset, "_is_reparse_point", None)
    assert helper is not None, "reparse-point detection helper is missing"
    reparse_attribute = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

    class ReparsePath:
        def lstat(self):
            return type("Metadata", (), {"st_file_attributes": reparse_attribute})()

    assert helper(ReparsePath()) is True


@pytest.mark.parametrize("target_kind", ["images", "labels"])
def test_materialize_rejects_redirected_output_directory(tmp_path: Path, target_kind: str):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    redirected_parent = output / target_kind
    redirected_parent.mkdir(parents=True)
    redirected = redirected_parent / "train"
    outside = tmp_path / f"outside-{target_kind}"
    outside.mkdir()
    try:
        redirected.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are not supported on this platform: {exc}")

    with pytest.raises(ValueError, match="unsafe output directory"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert not any(outside.iterdir())


def test_canonical_manifest_controls_assignment_independent_of_record_order(tmp_path: Path):
    records = make_records(tmp_path)
    expected = split_records(records, seed=20260705, group_span=5)
    canonical = tmp_path / "canonical.csv"
    write_canonical_manifest(canonical, expected, group_span=5)

    actual = split_records_from_manifest(list(reversed(records)), canonical, group_span=5)

    assert actual == expected


def test_canonical_manifest_rejects_changed_label_hash(tmp_path: Path):
    records = make_records(tmp_path)
    expected = split_records(records, seed=20260705, group_span=5)
    canonical = tmp_path / "canonical.csv"
    write_canonical_manifest(canonical, expected, group_span=5)
    changed = records[0]
    changed.label.write_text("0 0.4 0.4 0.2 0.2\n", encoding="utf-8")

    try:
        split_records_from_manifest(records, canonical, group_span=5)
    except ValueError as exc:
        assert changed.image.name in str(exc)
        assert "label_sha256 mismatch" in str(exc)
    else:
        raise AssertionError("changed label hash was accepted")


def test_canonical_manifest_rejects_missing_source_file(tmp_path: Path):
    records = make_records(tmp_path)
    expected = split_records(records, seed=20260705, group_span=5)
    canonical = tmp_path / "canonical.csv"
    write_canonical_manifest(canonical, expected, group_span=5)
    missing = records[0]

    try:
        split_records_from_manifest(records[1:], canonical, group_span=5)
    except ValueError as exc:
        assert missing.image.name in str(exc)
        assert "missing canonical files" in str(exc)
    else:
        raise AssertionError("missing source file was accepted")


def test_canonical_manifest_rejects_extra_source_file(tmp_path: Path):
    records = make_records(tmp_path)
    expected = split_records(records, seed=20260705, group_span=5)
    canonical = tmp_path / "canonical.csv"
    write_canonical_manifest(canonical, expected, group_span=5)
    image = tmp_path / "ir_r1_base_air_999999.png"
    label = tmp_path / "ir_r1_base_air_999999.txt"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(image)
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    extra = DatasetRecord(image.stem, image, label, "ir", "air", 999999)

    try:
        split_records_from_manifest([*records, extra], canonical, group_span=5)
    except ValueError as exc:
        assert image.name in str(exc)
        assert "extra files" in str(exc)
    else:
        raise AssertionError("extra source file was accepted")


def test_canonical_manifest_rejects_changed_image_hash(tmp_path: Path):
    records = make_records(tmp_path)
    expected = split_records(records, seed=20260705, group_span=5)
    canonical = tmp_path / "canonical.csv"
    write_canonical_manifest(canonical, expected, group_span=5)
    changed = records[0]
    Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(changed.image)

    try:
        split_records_from_manifest(records, canonical, group_span=5)
    except ValueError as exc:
        assert changed.image.name in str(exc)
        assert "image_sha256 mismatch" in str(exc)
    else:
        raise AssertionError("changed image hash was accepted")
