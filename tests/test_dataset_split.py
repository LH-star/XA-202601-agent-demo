import csv
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import tools.prepare_yolo_dataset as prepare_yolo_dataset
from tools.prepare_yolo_dataset import (
    DatasetRecord,
    DatasetSplit,
    load_records,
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


def make_duplicate_stem_record(records: list[DatasetRecord]) -> DatasetRecord:
    original = records[0]
    duplicate_image = original.image.with_suffix(".jpg")
    Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(duplicate_image)
    return DatasetRecord(
        original.stem,
        duplicate_image,
        original.label,
        original.sensor,
        original.scene,
        original.numeric_id,
    )


def test_load_records_rejects_duplicate_image_stem_across_extensions(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "classes.txt").write_text("soldier\n", encoding="utf-8")
    records = make_records(source)
    make_duplicate_stem_record(records)

    with pytest.raises(ValueError, match="duplicate.*stem|ambiguous.*stem"):
        load_records(source)


def test_load_records_rejects_case_mismatched_image_and_label_stems(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "classes.txt").write_text("soldier\n", encoding="utf-8")
    image_stem = "IR_r1_base_air_000001"
    label_stem = "ir_r1_base_air_000001"
    image = source / f"{image_stem}.png"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(image)
    (source / f"{label_stem}.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="case|exact|ambiguous.*stem"):
        load_records(source)


def test_split_records_rejects_duplicate_stem_identity(tmp_path: Path):
    records = make_records(tmp_path)
    duplicate = make_duplicate_stem_record(records)

    with pytest.raises(ValueError, match="duplicate.*stem|ambiguous.*stem"):
        split_records([*records, duplicate], seed=7, group_span=5)


def test_materialize_rejects_duplicate_stem_before_output_writes(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    duplicate = make_duplicate_stem_record(records)
    output = tmp_path / "output"
    split = DatasetSplit((records[0], duplicate), (), ())

    with pytest.raises(ValueError, match="duplicate.*stem|ambiguous.*stem"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert not output.exists()


def test_materialize_rejects_case_mismatched_record_stems_before_output_writes(
    tmp_path: Path,
):
    source = tmp_path / "source"
    source.mkdir()
    image_stem = "IR_r1_base_air_000001"
    label_stem = "ir_r1_base_air_000001"
    image = source / f"{image_stem}.png"
    label = source / f"{label_stem}.txt"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(image)
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    record = DatasetRecord(image_stem, image, label, "ir", "air", 1)
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="case|exact|ambiguous.*stem"):
        materialize_dataset(
            DatasetSplit((record,), (), ()),
            ["soldier"],
            output,
            seed=7,
            group_span=5,
        )

    assert not output.exists()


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


@pytest.mark.parametrize("replacement_point", ["before_future_copy", "before_final_validation"])
def test_materialize_rejects_source_inode_replacement_after_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement_point: str,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    ordered_records = [*split.train, *split.val, *split.test]
    victim = (
        ordered_records[-1].label
        if replacement_point == "before_future_copy"
        else ordered_records[0].image
    )
    original_bytes = victim.read_bytes()
    original_identity = (victim.stat().st_dev, victim.stat().st_ino)
    total_copy_calls = 2 * len(ordered_records)
    real_copy_or_verify = prepare_yolo_dataset._copy_or_verify
    call_count = 0
    injected = False

    def replace_with_same_bytes() -> None:
        nonlocal injected
        replacement = victim.with_name(f".{victim.name}.replacement")
        replacement.write_bytes(original_bytes)
        replacement.replace(victim)
        injected = True

    def copy_then_inject(*args, **kwargs):
        nonlocal call_count
        result = real_copy_or_verify(*args, **kwargs)
        call_count += 1
        if replacement_point == "before_future_copy" and call_count == 1:
            replace_with_same_bytes()
        elif replacement_point == "before_final_validation" and call_count == total_copy_calls:
            replace_with_same_bytes()
        return result

    monkeypatch.setattr(prepare_yolo_dataset, "_copy_or_verify", copy_then_inject)
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="source.*changed|identity.*changed|snapshot"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert injected
    assert victim.read_bytes() == original_bytes
    assert (victim.stat().st_dev, victim.stat().st_ino) != original_identity
    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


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


@pytest.mark.parametrize("target_kind", ["image", "label"])
def test_materialize_migrates_destination_linked_to_different_source_member(
    tmp_path: Path,
    target_kind: str,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    target_record = split.train[0]
    target_source = getattr(target_record, target_kind)
    other_source = next(
        getattr(record, target_kind)
        for record in records
        if getattr(record, target_kind) != target_source
        and file_sha256(getattr(record, target_kind)) == file_sha256(target_source)
    )
    output = tmp_path / "output"
    destination = output / f"{target_kind}s" / "train" / target_source.name
    destination.parent.mkdir(parents=True)
    try:
        os.link(other_source, destination)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"hard links are not supported on this platform: {exc}")
    assert other_source.samefile(destination)
    target_hash = file_sha256(target_source)
    other_hash = file_sha256(other_source)

    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)
    linked_to_any_source = any(
        source_member.samefile(destination)
        for record in records
        for source_member in (record.image, record.label)
    )
    destination.write_bytes(b"changed cross-linked destination")

    assert not linked_to_any_source
    assert file_sha256(target_source) == target_hash
    assert file_sha256(other_source) == other_hash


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


@pytest.mark.parametrize("extra_kind", ["image", "label"])
def test_materialize_rejects_extra_output_files_before_success_metadata(
    tmp_path: Path,
    extra_kind: str,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)
    if extra_kind == "image":
        extra = output / "images" / "train" / "ir_r1_base_air_999999.png"
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(extra)
    else:
        extra = output / "labels" / "train" / "ir_r1_base_air_999999.txt"
        extra.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="exact|unexpected|file set") as exc_info:
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert extra.name in str(exc_info.value)
    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


@pytest.mark.parametrize("injection_point", ["before_first", "after_first", "after_last"])
def test_materialize_rejects_late_output_file_during_metadata_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    injection_point: str,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    late_file = output / "images" / "train" / "ir_r1_base_air_999999.png"
    real_atomic_write = prepare_yolo_dataset._atomic_write_text
    call_count = 0

    def inject_late_file() -> None:
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(late_file)

    def atomic_write_with_injection(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if injection_point == "before_first" and call_count == 1:
            inject_late_file()
        result = real_atomic_write(*args, **kwargs)
        if injection_point == "after_first" and call_count == 1:
            inject_late_file()
        elif injection_point == "after_last" and call_count == 3:
            inject_late_file()
        return result

    monkeypatch.setattr(
        prepare_yolo_dataset,
        "_atomic_write_text",
        atomic_write_with_injection,
    )

    with pytest.raises(ValueError, match="exact|unexpected|file set"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert late_file.is_file()
    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


def test_materialize_rejects_output_directory_replacement_during_metadata_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    real_atomic_write = prepare_yolo_dataset._atomic_write_text
    injected = False

    def replace_directory_before_first_write(*args, **kwargs):
        nonlocal injected
        if not injected:
            image_dir = output / "images" / "train"
            saved_dir = tmp_path / "saved-train-images"
            image_dir.replace(saved_dir)
            image_dir.mkdir()
            for member in saved_dir.iterdir():
                (image_dir / member.name).write_bytes(member.read_bytes())
            injected = True
        return real_atomic_write(*args, **kwargs)

    monkeypatch.setattr(
        prepare_yolo_dataset,
        "_atomic_write_text",
        replace_directory_before_first_write,
    )

    with pytest.raises(ValueError, match="output directory.*identity|identity.*changed"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert injected
    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


def test_materialize_rechecks_source_snapshot_after_all_metadata_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    victim = split.train[0].image
    original_bytes = victim.read_bytes()
    real_atomic_write = prepare_yolo_dataset._atomic_write_text
    call_count = 0

    def replace_source_after_last_write(*args, **kwargs):
        nonlocal call_count
        result = real_atomic_write(*args, **kwargs)
        call_count += 1
        if call_count == 3:
            replacement = victim.with_name(f".{victim.name}.replacement")
            replacement.write_bytes(original_bytes)
            replacement.replace(victim)
        return result

    monkeypatch.setattr(
        prepare_yolo_dataset,
        "_atomic_write_text",
        replace_source_after_last_write,
    )
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="source snapshot.*changed"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


@pytest.mark.parametrize(
    "metadata_name",
    ["dataset.yaml", "split_manifest.json", "split_manifest.csv"],
)
@pytest.mark.parametrize("tamper_kind", ["content", "identity"])
def test_materialize_rejects_tampered_success_metadata_after_atomic_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metadata_name: str,
    tamper_kind: str,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    real_atomic_write = prepare_yolo_dataset._atomic_write_text

    def tamper_after_write(destination: Path, *args, **kwargs):
        published_identity = real_atomic_write(destination, *args, **kwargs)
        if destination.name != metadata_name:
            return published_identity
        if tamper_kind == "identity":
            replacement = destination.with_name(f".{destination.name}.replacement")
            replacement.write_bytes(destination.read_bytes())
            replacement.replace(destination)
            return published_identity
        if metadata_name == "dataset.yaml":
            metadata = yaml.safe_load(destination.read_text(encoding="utf-8"))
            metadata["path"] = "tampered/output"
            destination.write_text(
                yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
        elif metadata_name == "split_manifest.json":
            metadata = json.loads(destination.read_text(encoding="utf-8"))
            metadata["counts"]["train"] += 1
            destination.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            expected_hash = file_sha256(split.train[0].image)
            content = destination.read_text(encoding="utf-8")
            assert expected_hash in content
            destination.write_text(
                content.replace(expected_hash, "0" * 64, 1),
                encoding="utf-8",
            )
        return published_identity

    monkeypatch.setattr(
        prepare_yolo_dataset,
        "_atomic_write_text",
        tamper_after_write,
    )

    with pytest.raises(ValueError, match="metadata"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    for name in ("dataset.yaml", "split_manifest.json", "split_manifest.csv"):
        assert not (output / name).exists()


def test_materialize_publishes_dataset_yaml_as_last_completion_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"
    real_atomic_write = prepare_yolo_dataset._atomic_write_text
    write_order: list[str] = []

    def record_write_order(destination: Path, *args, **kwargs):
        write_order.append(destination.name)
        return real_atomic_write(destination, *args, **kwargs)

    monkeypatch.setattr(prepare_yolo_dataset, "_atomic_write_text", record_write_order)

    materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert write_order == [
        "split_manifest.json",
        "split_manifest.csv",
        "dataset.yaml",
    ]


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


@pytest.mark.parametrize("relation", ["same", "ancestor", "descendant"])
def test_materialize_rejects_source_output_tree_overlap_before_writes(
    tmp_path: Path,
    relation: str,
):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = {
        "same": source,
        "ancestor": tmp_path,
        "descendant": source / "generated",
    }[relation]
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    with pytest.raises(ValueError, match="source.*output|output.*source|overlap"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before


def test_materialize_checks_tree_overlap_before_invalidating_success_metadata(tmp_path: Path):
    output = tmp_path / "workspace"
    source = output / "source"
    source.mkdir(parents=True)
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    metadata = output / "dataset.yaml"
    metadata.write_text("prior-success-marker\n", encoding="utf-8")

    with pytest.raises(ValueError, match="source.*output|output.*source|overlap"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert metadata.read_text(encoding="utf-8") == "prior-success-marker\n"
    assert not (output / "images").exists()
    assert not (output / "labels").exists()


def test_materialize_rejects_reparsed_source_output_overlap_before_writes(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    alias = tmp_path / "source-alias"
    try:
        alias.symlink_to(source, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are not supported on this platform: {exc}")
    output = alias / "generated"

    with pytest.raises(ValueError, match="source.*output|output.*source|overlap"):
        materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert not (source / "generated").exists()


def test_copy_or_verify_rejects_identical_source_and_destination(tmp_path: Path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"immutable source")
    before = source.stat()

    with pytest.raises(ValueError, match="source.*destination|destination.*source|same path"):
        prepare_yolo_dataset._copy_or_verify(source, source)

    after = source.stat()
    assert source.read_bytes() == b"immutable source"
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)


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
