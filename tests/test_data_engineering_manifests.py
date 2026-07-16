import builtins
import csv
import hashlib
import json
import stat
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from common.errors import ConfigError, InputError
from data_pipeline.dataset import MultiModalManifestDataset, pil_to_chw_float32
from data_pipeline.image_processing import (
    PROCESS_MODES,
    get_process_parameters,
    processing_backend,
    sensor_from_filename,
)
from data_pipeline.manifest_paths import resolve_manifest_path
import tools.make_processed_yolo_dataset as processed_dataset_tool
from tools.build_incremental_manifest import build_incremental_manifest
from tools.build_scene_manifest import build_scene_manifest
from tools.make_processed_yolo_dataset import make_processed_dataset, process_image
from tools.prepare_yolo_dataset import DatasetRecord, materialize_dataset, split_records


ROOT = Path(__file__).resolve().parents[1]


def make_yolo_dataset(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    records = []
    for sensor, scene in (("ir", "air"), ("sar", "sea")):
        for index in range(20):
            stem = f"{sensor}_r1_base_{scene}_{index:06d}"
            image = source / f"{stem}.png"
            label = source / f"{stem}.txt"
            Image.fromarray(np.full((16, 16), 64 + index, dtype=np.uint8)).save(image)
            label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            records.append(DatasetRecord(stem, image, label, sensor, scene, index))

    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "yolo"
    materialize_dataset(split, ["vehicle"], output, seed=7, group_span=5)
    return output


def make_empty_yolo_source(root: Path) -> Path:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    return root


def make_minimal_yolo_source(root: Path) -> Path:
    make_empty_yolo_source(root)
    image_path = root / "images" / "train" / "ir_r1_base_air_000001.png"
    Image.new("L", (8, 8), 64).save(image_path)
    (root / "labels" / "train" / "ir_r1_base_air_000001.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    return root


def make_minimal_processed_source(root: Path) -> Path:
    raw = make_minimal_yolo_source(root / "raw")
    processed = root / "prepared"
    make_processed_dataset(raw, processed, mode="raw")
    return processed


def test_processed_dataset_preserves_metadata_and_labels(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    source_labels = {
        path.relative_to(dataset): path.read_bytes()
        for path in (dataset / "labels").rglob("*.txt")
    }

    summary = make_processed_dataset(dataset, output, mode="sharpen")

    assert summary["mode"] == "sharpen"
    assert (output / "dataset.yaml").is_file()
    assert (output / "split_manifest.json").is_file()
    assert (output / "split_manifest.csv").is_file()
    assert (output / "augmentation_report.md").is_file()
    assert yaml.safe_load((output / "dataset.yaml").read_text(encoding="utf-8"))["names"] == {0: "vehicle"}
    assert sorted(path.name for path in (dataset / "labels" / "train").glob("*.txt")) == sorted(
        path.name for path in (output / "labels" / "train").glob("*.txt")
    )
    assert {
        path.relative_to(output): path.read_bytes()
        for path in (output / "labels").rglob("*.txt")
    } == source_labels


@pytest.mark.parametrize("relationship", ["same", "output_child", "input_child"])
def test_processed_dataset_rejects_overlapping_paths_before_writes(tmp_path: Path, relationship: str):
    if relationship == "input_child":
        output = tmp_path / "outer"
        output.mkdir()
        dataset = make_yolo_dataset(output)
    else:
        dataset = make_yolo_dataset(tmp_path)
        output = dataset if relationship == "same" else dataset / "processed"
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ValueError, match="overlap"):
        make_processed_dataset(dataset, output, mode="raw")

    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_processed_dataset_rejects_nonempty_output_without_modification(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    nested = output / "keep"
    nested.mkdir(parents=True)
    marker = nested / "marker.bin"
    marker.write_bytes(b"do not overwrite\x00")

    with pytest.raises(ValueError, match="empty"):
        make_processed_dataset(dataset, output, mode="raw")

    assert marker.read_bytes() == b"do not overwrite\x00"
    assert sorted(path.relative_to(output) for path in output.rglob("*")) == [Path("keep"), Path("keep/marker.bin")]


def test_processed_dataset_rejects_file_destination_without_modification(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.write_bytes(b"not a directory")

    with pytest.raises(ValueError, match="directory"):
        make_processed_dataset(dataset, output, mode="raw")

    assert output.read_bytes() == b"not a directory"


def test_processed_dataset_rejects_symlink_destination(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    target = tmp_path / "symlink-target"
    target.mkdir()
    output = tmp_path / "processed"
    try:
        output.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    with pytest.raises(ValueError, match="link|reparse"):
        make_processed_dataset(dataset, output, mode="raw")

    assert list(target.iterdir()) == []


def test_destination_leaf_swap_to_symlink_is_rejected(tmp_path: Path, monkeypatch):
    dataset = make_minimal_yolo_source(tmp_path / "source")
    output = tmp_path / "processed"
    output.mkdir()
    target = tmp_path / "swap-target"
    target.mkdir()
    real_lstat = processed_dataset_tool._lstat_if_exists
    swapped = False

    def lstat_then_swap(path: Path):
        nonlocal swapped
        metadata = real_lstat(path)
        if Path(path) == output and not swapped:
            output.rmdir()
            try:
                output.symlink_to(target, target_is_directory=True)
            except OSError as exc:
                output.mkdir()
                pytest.skip(f"directory symlinks are unavailable: {exc}")
            swapped = True
        return metadata

    monkeypatch.setattr(processed_dataset_tool, "_lstat_if_exists", lstat_then_swap)

    with pytest.raises(ValueError, match="link|reparse|changed"):
        make_processed_dataset(dataset, output, mode="raw")

    assert swapped
    assert list(target.iterdir()) == []


def test_link_helper_recognizes_symlink_metadata():
    metadata = SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0)

    assert processed_dataset_tool._is_link_or_reparse(metadata)


def test_link_helper_recognizes_reparse_metadata(monkeypatch):
    reparse_flag = 0x0400
    monkeypatch.setattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, raising=False)
    metadata = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=reparse_flag)

    assert processed_dataset_tool._is_link_or_reparse(metadata)


def test_source_dataset_root_link_is_rejected_before_destination_parent_creation(tmp_path: Path):
    real_source = make_minimal_yolo_source(tmp_path / "real-source")
    source = tmp_path / "source-link"
    try:
        source.symlink_to(real_source.resolve(), target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")
    output = tmp_path / "missing-parent" / "processed"

    with pytest.raises(ValueError, match=r"input dataset.*(?:link|reparse)"):
        make_processed_dataset(source, output, mode="raw")

    assert not output.parent.exists()


def test_source_preflight_plan_snapshots_fully_decoded_image_dimensions(tmp_path: Path):
    source = make_minimal_yolo_source(tmp_path / "source")

    planned_samples = processed_dataset_tool._plan_source_dataset(source)

    planned_image = planned_samples["train"]["ir_r1_base_air_000001"].image
    assert planned_image.dimensions == (8, 8)


@pytest.mark.parametrize(
    ("member_kind", "replacement_kind"),
    [
        ("image", "symlink"),
        ("label", "symlink"),
        ("image", "regular"),
        ("label", "regular"),
    ],
)
def test_source_member_swap_after_preflight_is_rejected(
    tmp_path: Path,
    monkeypatch,
    member_kind: str,
    replacement_kind: str,
):
    source = make_minimal_yolo_source(tmp_path / "source")
    image_path = source / "images" / "train" / "ir_r1_base_air_000001.png"
    label_path = source / "labels" / "train" / "ir_r1_base_air_000001.txt"
    member = image_path if member_kind == "image" else label_path
    backup = tmp_path / f"original-{member.name}"
    replacement = tmp_path / f"replacement-{member.name}"
    if member_kind == "image":
        Image.new("L", (8, 8), 192).save(replacement)
    else:
        replacement.write_text("1 0.25 0.25 0.1 0.1\n", encoding="utf-8")
    original_bytes = member.read_bytes()
    replacement_bytes = replacement.read_bytes()
    output = tmp_path / "processed"
    real_build = processed_dataset_tool._build_processed_dataset
    swap_attempted = False

    def swap_then_build(*args, **kwargs):
        nonlocal swap_attempted
        member.replace(backup)
        if replacement_kind == "symlink":
            try:
                member.symlink_to(replacement.resolve())
            except OSError as exc:
                backup.replace(member)
                pytest.skip(f"file symlinks are unavailable: {exc}")
        else:
            replacement.replace(member)
        swap_attempted = True
        return real_build(*args, **kwargs)

    monkeypatch.setattr(processed_dataset_tool, "_build_processed_dataset", swap_then_build)

    with pytest.raises(ValueError, match=r"source (?:image|label) member.*(?:changed|link|reparse)"):
        make_processed_dataset(source, output, mode="raw")

    assert swap_attempted
    assert backup.read_bytes() == original_bytes
    assert member.read_bytes() == replacement_bytes
    assert not output.exists()


def test_empty_arbitrary_source_is_rejected_before_destination_parent_creation(tmp_path: Path):
    source = tmp_path / "empty"
    source.mkdir()
    output = tmp_path / "missing-parent" / "processed"

    with pytest.raises(ValueError, match="images"):
        make_processed_dataset(source, output, mode="raw")

    assert not output.parent.exists()


@pytest.mark.parametrize("missing_root", ["images", "labels"])
def test_missing_source_data_root_is_rejected_before_writes(tmp_path: Path, missing_root: str):
    source = make_minimal_yolo_source(tmp_path / "source")
    root = source / missing_root
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        else:
            path.rmdir()
    root.rmdir()
    output = tmp_path / "missing-parent" / "processed"

    with pytest.raises(ValueError, match=missing_root):
        make_processed_dataset(source, output, mode="raw")

    assert not output.parent.exists()


def test_same_stem_image_extension_collision_is_rejected_before_writes(tmp_path: Path):
    source = make_minimal_yolo_source(tmp_path / "source")
    Image.new("L", (8, 8), 32).save(source / "images" / "train" / "ir_r1_base_air_000001.jpg")
    output = tmp_path / "missing-parent" / "processed"

    with pytest.raises(ValueError, match="collision"):
        make_processed_dataset(source, output, mode="raw")

    assert not output.parent.exists()


def test_source_image_label_stem_mismatch_is_rejected_before_writes(tmp_path: Path):
    source = make_minimal_yolo_source(tmp_path / "source")
    label = source / "labels" / "train" / "ir_r1_base_air_000001.txt"
    label.rename(label.with_name("ir_r1_base_air_999999.txt"))
    output = tmp_path / "missing-parent" / "processed"

    with pytest.raises(ValueError, match="stems"):
        make_processed_dataset(source, output, mode="raw")

    assert not output.parent.exists()


@pytest.mark.parametrize("linked_item", ["images_root", "labels_root", "image_file", "label_file"])
def test_source_links_are_rejected_before_writes(tmp_path: Path, linked_item: str):
    source = make_minimal_yolo_source(tmp_path / "source")
    if linked_item.endswith("_root"):
        name = linked_item.removesuffix("_root")
        link = source / name
        target = source / f"real-{name}"
        link.rename(target)
        target_is_directory = True
    else:
        pattern = "*.png" if linked_item == "image_file" else "*.txt"
        link = next(source.rglob(pattern))
        target = tmp_path / f"linked-{link.name}"
        link.rename(target)
        target_is_directory = False
    try:
        link.symlink_to(target.resolve(), target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")
    output = tmp_path / "missing-parent" / "processed"

    with pytest.raises(ValueError, match="link|reparse"):
        make_processed_dataset(source, output, mode="raw")

    assert not output.parent.exists()


def test_absent_destination_parent_is_created_after_source_preflight(tmp_path: Path):
    source = make_minimal_yolo_source(tmp_path / "source")
    output = tmp_path / "new-parent" / "processed"

    summary = make_processed_dataset(source, output, mode="raw")

    assert summary["output"] == str(output.resolve())
    assert (output / "images" / "train" / "ir_r1_base_air_000001.png").is_file()


def test_train_only_source_without_optional_split_directories_succeeds(tmp_path: Path):
    source = tmp_path / "source"
    image_dir = source / "images" / "train"
    label_dir = source / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    image_path = image_dir / "ir_r1_base_air_000001.png"
    Image.new("L", (8, 8), 64).save(image_path)
    (label_dir / "ir_r1_base_air_000001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    output = tmp_path / "processed"

    summary = make_processed_dataset(source, output, mode="raw")

    assert summary["counts"] == {"train": 1, "val": 0, "test": 0}
    manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"train": 1, "val": 0, "test": 0}
    assert manifest["splits"]["val"] == []
    assert manifest["splits"]["test"] == []
    for split in ("val", "test"):
        assert (output / "images" / split).is_dir()
        assert (output / "labels" / split).is_dir()


def test_processed_manifests_use_portable_paths_inside_output(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"

    make_processed_dataset(dataset, output, mode="raw")

    csv_path = output / "split_manifest.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        assert row["image_path"] == f"images/{row['split']}/{row['filename']}"
        assert row["label_path"] == f"labels/{row['split']}/{Path(row['filename']).stem}.txt"
        for field in ("image_path", "label_path"):
            resolved = resolve_manifest_path(row[field], csv_path)
            assert resolved.is_relative_to(output.resolve())
            assert resolved.is_file()

    json_path = output / "split_manifest.json"
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    for split, entries in manifest["splits"].items():
        for entry in entries:
            assert entry["image_path"] == f"images/{split}/{Path(entry['image_path']).name}"
            assert entry["label_path"] == f"labels/{split}/{Path(entry['label_path']).name}"
            for field in ("image_path", "label_path"):
                resolved = resolve_manifest_path(entry[field], json_path)
                assert resolved.is_relative_to(output.resolve())
                assert resolved.is_file()

    dataset_yaml = yaml.safe_load((output / "dataset.yaml").read_text(encoding="utf-8"))
    assert dataset_yaml["path"] == "."
    assert dataset_yaml["train"] == "images/train"
    assert dataset_yaml["val"] == "images/val"
    assert dataset_yaml["test"] == "images/test"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_processed_dataset_rejects_nonstandard_json_constants(tmp_path: Path, value: float):
    dataset = make_minimal_processed_source(tmp_path / "source")
    manifest_path = dataset / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["metadata"] = {"thresholds": [0.5, {"value": value}]}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(InputError, match="split_manifest.json.*finite|non-standard"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


@pytest.mark.parametrize(
    "corruption",
    ["root", "counts", "splits", "split_entries", "entry", "entry_path"],
)
def test_processed_dataset_rejects_invalid_json_container_types(
    tmp_path: Path,
    corruption: str,
):
    dataset = make_minimal_processed_source(tmp_path / "source")
    manifest_path = dataset / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if corruption == "root":
        manifest = []
    elif corruption == "counts":
        manifest["counts"] = []
    elif corruption == "splits":
        manifest["splits"] = []
    elif corruption == "split_entries":
        manifest["splits"]["train"] = {}
    elif corruption == "entry":
        manifest["splits"]["train"][0] = []
    else:
        manifest["splits"]["train"][0]["image_path"] = 7
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(InputError, match="JSON manifest"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


@pytest.mark.parametrize(
    "corruption",
    ["missing_key", "extra_key", "boolean", "float", "negative"],
)
def test_processed_dataset_rejects_invalid_json_counts(
    tmp_path: Path,
    corruption: str,
):
    dataset = make_minimal_processed_source(tmp_path / "source")
    manifest_path = dataset / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = manifest["counts"]
    if corruption == "missing_key":
        del counts["test"]
    elif corruption == "extra_key":
        counts["holdout"] = 0
    elif corruption == "boolean":
        counts["train"] = True
    elif corruption == "float":
        counts["train"] = 1.0
    else:
        counts["train"] = -1
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(InputError, match="JSON manifest counts"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


def test_processed_dataset_rejects_nonfinite_yaml_metadata_recursively(tmp_path: Path):
    dataset = make_minimal_processed_source(tmp_path / "source")
    dataset_yaml_path = dataset / "dataset.yaml"
    dataset_yaml = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8"))
    dataset_yaml["metadata"] = {"thresholds": [0.5, {"value": float("nan")}]}
    dataset_yaml_path.write_text(
        yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="dataset.yaml.*finite"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


@pytest.mark.parametrize("content", ["- not-a-mapping\n", "path: [\n"])
def test_processed_dataset_wraps_invalid_yaml_as_config_error(tmp_path: Path, content: str):
    dataset = make_minimal_yolo_source(tmp_path / "source")
    (dataset / "dataset.yaml").write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError, match="dataset.yaml"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


def test_processed_cli_reports_malformed_yaml_as_one_json_error(tmp_path: Path, capsys):
    dataset = make_minimal_yolo_source(tmp_path / "source")
    (dataset / "dataset.yaml").write_text("path: [\n", encoding="utf-8")

    exit_code = processed_dataset_tool.main(
        ["--input", str(dataset), "--output", str(tmp_path / "output"), "--mode", "raw"]
    )

    captured = capsys.readouterr()
    output_lines = captured.out.splitlines()
    assert exit_code == 2
    assert captured.err == ""
    assert len(output_lines) == 1
    payload = json.loads(output_lines[0])
    assert payload["ok"] is False
    assert "dataset.yaml" in payload["error"]


def test_processed_dataset_wraps_json_parser_recursion_as_input_error(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_minimal_processed_source(tmp_path / "source")
    manifest_path = dataset / "split_manifest.json"

    def fail_with_recursion(*args, **kwargs):
        raise RecursionError("maliciously nested JSON")

    monkeypatch.setattr(processed_dataset_tool.json, "loads", fail_with_recursion)

    with pytest.raises(InputError, match=r"split_manifest\.json.*recursion|recursive"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


def test_processed_dataset_wraps_yaml_parser_recursion_as_config_error(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_minimal_yolo_source(tmp_path / "source")
    dataset_yaml = dataset / "dataset.yaml"
    dataset_yaml.write_text("path: .\n", encoding="utf-8")

    def fail_with_recursion(*args, **kwargs):
        raise RecursionError("maliciously nested YAML")

    monkeypatch.setattr(processed_dataset_tool.yaml, "safe_load", fail_with_recursion)

    with pytest.raises(ConfigError, match=r"dataset\.yaml.*recursion|recursive"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


@pytest.mark.parametrize("failure", ["unicode", "oserror"])
def test_processed_dataset_wraps_dataset_yaml_read_failures(
    tmp_path: Path,
    monkeypatch,
    failure: str,
):
    dataset = make_minimal_yolo_source(tmp_path / "source")
    dataset_yaml = dataset / "dataset.yaml"
    dataset_yaml.write_text("path: .\n", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_for_dataset_yaml(path: Path, *args, **kwargs):
        if path == dataset_yaml:
            if failure == "unicode":
                raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte")
            raise PermissionError("access denied")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_for_dataset_yaml)

    with pytest.raises(ConfigError, match=r"dataset\.yaml.*read|unable"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


def test_processed_dataset_does_not_wrap_dataset_yaml_programming_errors(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_minimal_yolo_source(tmp_path / "source")
    dataset_yaml = dataset / "dataset.yaml"
    dataset_yaml.write_text("path: .\n", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_for_dataset_yaml(path: Path, *args, **kwargs):
        if path == dataset_yaml:
            raise RuntimeError("unexpected programming error")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_for_dataset_yaml)

    with pytest.raises(RuntimeError, match="unexpected programming error"):
        make_processed_dataset(dataset, tmp_path / "output", mode="raw")


@pytest.mark.parametrize("mode", ["raw", "brightness"])
def test_processed_manifests_synthesize_missing_source_hashes(tmp_path: Path, mode: str):
    dataset = make_yolo_dataset(tmp_path)
    csv_path = dataset / "split_manifest.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = [
            field
            for field in (reader.fieldnames or [])
            if field not in {"image_sha256", "label_sha256"}
        ]
    for row in rows:
        row.pop("image_sha256", None)
        row.pop("label_sha256", None)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = dataset / "split_manifest.json"
    source_manifest = json.loads(json_path.read_text(encoding="utf-8"))
    for entries in source_manifest["splits"].values():
        for entry in entries:
            entry.pop("image_sha256", None)
            entry.pop("label_sha256", None)
    json_path.write_text(json.dumps(source_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    output = tmp_path / "processed"
    make_processed_dataset(dataset, output, mode=mode)

    with (output / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        output_rows = list(reader)
        assert {"image_sha256", "label_sha256"}.issubset(reader.fieldnames or [])
    output_manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    json_hashes = {}
    for split, entries in output_manifest["splits"].items():
        for entry in entries:
            stem = Path(entry["image_path"]).stem
            source_image = dataset / "images" / split / Path(entry["image_path"]).name
            source_label = dataset / "labels" / split / Path(entry["label_path"]).name
            expected = (
                hashlib.sha256(source_image.read_bytes()).hexdigest(),
                hashlib.sha256(source_label.read_bytes()).hexdigest(),
            )
            assert (entry["image_sha256"], entry["label_sha256"]) == expected
            json_hashes[(split, stem)] = expected
    assert output_rows
    for row in output_rows:
        key = (row["split"], Path(row["image_path"]).stem)
        assert (row["image_sha256"], row["label_sha256"]) == json_hashes[key]


@pytest.mark.parametrize("manifest_format", ["csv", "json"])
def test_processed_manifests_do_not_overwrite_incorrect_source_hashes(
    tmp_path: Path,
    manifest_format: str,
):
    dataset = make_yolo_dataset(tmp_path)
    if manifest_format == "csv":
        manifest_path = dataset / "split_manifest.csv"
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fieldnames = list(reader.fieldnames or [])
        rows[0]["image_sha256"] = "0" * 64
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        manifest_path = dataset / "split_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["splits"]["train"][0]["label_sha256"] = "f" * 64
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    output = tmp_path / "processed"
    with pytest.raises(ValueError, match="stale .*_sha256"):
        make_processed_dataset(dataset, output, mode="raw")

    assert not output.exists()


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_csv_row",
        "duplicate_csv_row",
        "missing_json_entry",
        "duplicate_json_entry",
        "missing_json_split",
        "stale_json_counts",
        "manifest_path_disagreement",
        "stale_csv_image_hash",
        "stale_json_label_hash",
        "missing_csv_hash_column",
        "missing_json_hash_field",
    ],
)
def test_processed_validation_rejects_incomplete_or_stale_manifests(
    tmp_path: Path,
    monkeypatch,
    corruption: str,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    real_build = processed_dataset_tool._build_processed_dataset

    def build_then_corrupt(*args, **kwargs):
        summary = real_build(*args, **kwargs)
        stage = Path(args[1])
        csv_path = stage / "split_manifest.csv"
        json_path = stage / "split_manifest.json"
        if "csv" in corruption:
            with csv_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                fieldnames = list(reader.fieldnames or [])
            if corruption == "missing_csv_row":
                rows.pop()
            elif corruption == "duplicate_csv_row":
                rows.append(dict(rows[0]))
            elif corruption == "stale_csv_image_hash":
                rows[0]["image_sha256"] = "0" * 64
            elif corruption == "missing_csv_hash_column":
                fieldnames.remove("image_sha256")
                for row in rows:
                    row.pop("image_sha256")
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        else:
            manifest = json.loads(json_path.read_text(encoding="utf-8"))
            train_entries = manifest["splits"]["train"]
            if corruption == "missing_json_entry":
                train_entries.pop()
            elif corruption == "duplicate_json_entry":
                train_entries.append(dict(train_entries[0]))
            elif corruption == "missing_json_split":
                del manifest["splits"]["test"]
            elif corruption == "stale_json_counts":
                manifest["counts"]["train"] += 1
            elif corruption == "manifest_path_disagreement":
                train_entries[0]["label_path"], train_entries[1]["label_path"] = (
                    train_entries[1]["label_path"],
                    train_entries[0]["label_path"],
                )
            elif corruption == "stale_json_label_hash":
                train_entries[0]["label_sha256"] = "f" * 64
            elif corruption == "missing_json_hash_field":
                train_entries[0].pop("label_sha256")
            json_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    monkeypatch.setattr(processed_dataset_tool, "_build_processed_dataset", build_then_corrupt)

    with pytest.raises(ValueError):
        make_processed_dataset(dataset, output, mode="raw")

    assert not output.exists()


def test_fallback_json_records_source_image_hash_for_nonraw_output(tmp_path: Path):
    source = make_minimal_yolo_source(tmp_path / "source")
    source_image = source / "images" / "train" / "ir_r1_base_air_000001.png"
    output = tmp_path / "processed"

    make_processed_dataset(source, output, mode="brightness")

    output_image = output / "images" / "train" / source_image.name
    manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    entry = manifest["splits"]["train"][0]
    source_hash = hashlib.sha256(source_image.read_bytes()).hexdigest()
    assert hashlib.sha256(output_image.read_bytes()).hexdigest() != source_hash
    assert entry["image_sha256"] == source_hash


@pytest.mark.parametrize("corruption", ["truncated", "dimension_change"])
def test_processed_validation_loads_images_and_preserves_dimensions(tmp_path: Path, monkeypatch, corruption: str):
    source = make_minimal_yolo_source(tmp_path / "source")
    output = tmp_path / "processed"
    real_build = processed_dataset_tool._build_processed_dataset

    def build_then_corrupt(*args, **kwargs):
        summary = real_build(*args, **kwargs)
        stage = Path(args[1])
        image_path = next((stage / "images" / "train").iterdir())
        if corruption == "truncated":
            buffer = BytesIO()
            Image.new("L", (8, 8), 64).save(buffer, format="BMP")
            image_path.write_bytes(buffer.getvalue()[:-20])
        else:
            Image.new("L", (4, 5), 64).save(image_path)
        return summary

    monkeypatch.setattr(processed_dataset_tool, "_build_processed_dataset", build_then_corrupt)

    with pytest.raises(ValueError, match="invalid|dimensions"):
        make_processed_dataset(source, output, mode="brightness")

    assert not output.exists()


def test_truncated_source_image_is_rejected_before_destination_parent_creation(tmp_path: Path):
    source = make_empty_yolo_source(tmp_path / "source")
    source_image = source / "images" / "train" / "ir_r1_base_air_000001.bmp"
    buffer = BytesIO()
    Image.new("L", (8, 8), 64).save(buffer, format="BMP")
    source_image.write_bytes(buffer.getvalue()[:-20])
    (source / "labels" / "train" / "ir_r1_base_air_000001.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    with Image.open(source_image) as header_only_image:
        assert header_only_image.size == (8, 8)
    output = tmp_path / "missing-parent" / "processed"

    with pytest.raises(ValueError, match=r"source image is invalid: train/ir_r1_base_air_000001\.bmp"):
        make_processed_dataset(source, output, mode="raw")

    assert not output.parent.exists()


def test_processed_validation_uses_preflight_dimensions_without_reopening_source(
    tmp_path: Path,
    monkeypatch,
):
    source = make_minimal_yolo_source(tmp_path / "source")
    planned_samples = processed_dataset_tool._plan_source_dataset(source)
    stage = tmp_path / "stage"
    summary = processed_dataset_tool._build_processed_dataset(source, stage, planned_samples)
    real_open = processed_dataset_tool.Image.open
    staged_loads: list[Path] = []

    class LoadObservedImage:
        def __init__(self, image, path: Path):
            self._image = image
            self._path = path

        @property
        def size(self):
            return self._image.size

        def load(self):
            staged_loads.append(self._path)
            return self._image.load()

        def close(self):
            self._image.close()

    def open_stage_only(path, *args, **kwargs):
        resolved = Path(path).resolve()
        if resolved.is_relative_to(source.resolve()):
            raise AssertionError(f"validator reopened source image: {resolved}")
        image = real_open(path, *args, **kwargs)
        if resolved.is_relative_to(stage.resolve()):
            return LoadObservedImage(image, resolved)
        return image

    monkeypatch.setattr(processed_dataset_tool.Image, "open", open_stage_only)

    processed_dataset_tool._validate_processed_dataset(
        source,
        stage,
        summary["counts"],
        planned_samples=planned_samples,
    )

    assert staged_loads == [
        (stage / "images" / "train" / "ir_r1_base_air_000001.png").resolve()
    ]


def test_existing_empty_destination_is_replaced_only_after_staged_validation(tmp_path: Path, monkeypatch):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    real_validate = processed_dataset_tool._validate_processed_dataset
    validation_observations = []

    def validate_while_destination_is_untouched(source, stage, expected_counts, *args, **kwargs):
        validation_observations.append((stage, output.exists(), list(output.iterdir())))
        return real_validate(source, stage, expected_counts, *args, **kwargs)

    monkeypatch.setattr(processed_dataset_tool, "_validate_processed_dataset", validate_while_destination_is_untouched)

    summary = make_processed_dataset(dataset, output, mode="raw")

    assert validation_observations
    stage, existed_during_validation, contents_during_validation = validation_observations[0]
    assert stage != output
    assert existed_during_validation
    assert contents_during_validation == []
    assert summary["output"] == str(output.resolve())
    assert (output / "augmentation_report.md").is_file()


def test_existing_empty_destination_is_restored_when_promotion_fails(tmp_path: Path, monkeypatch):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    original_identity = (output.stat().st_dev, output.stat().st_ino)

    def fail_stage_promotion(source: Path, destination: Path):
        if Path(source).name == "dataset" and Path(destination) == output.resolve():
            raise OSError("injected promotion failure")
        return Path(source).replace(destination)

    monkeypatch.setattr(processed_dataset_tool, "_replace_path", fail_stage_promotion, raising=False)

    with pytest.raises(OSError, match="injected promotion failure"):
        make_processed_dataset(dataset, output, mode="raw")

    assert output.is_dir()
    assert list(output.iterdir()) == []
    assert (output.stat().st_dev, output.stat().st_ino) == original_identity
    assert not list(tmp_path.glob(f".{output.name}.*"))


def test_late_destination_file_is_restored_instead_of_deleted(tmp_path: Path, monkeypatch):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    original_identity = (output.stat().st_dev, output.stat().st_ino)
    late_contents = b"caller-owned data"
    real_replace = processed_dataset_tool._replace_path
    injected = False

    def inject_late_file_before_backup(source: Path, destination: Path):
        nonlocal injected
        if Path(source) == output.resolve() and not injected:
            injected = True
            (output / "late.txt").write_bytes(late_contents)
        return real_replace(source, destination)

    monkeypatch.setattr(
        processed_dataset_tool,
        "_replace_path",
        inject_late_file_before_backup,
    )

    with pytest.raises(ValueError, match="existing output directory must be empty"):
        make_processed_dataset(dataset, output, mode="raw")

    assert injected
    assert output.is_dir()
    assert (output.stat().st_dev, output.stat().st_ino) == original_identity
    assert (output / "late.txt").read_bytes() == late_contents


def test_replaced_destination_moved_to_backup_is_returned_to_destination(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    displaced_preflight_directory = tmp_path / "preflight-output"
    late_contents = b"replacement directory owned by caller"
    replacement_identity = None
    real_replace = processed_dataset_tool._replace_path
    injected = False

    def replace_destination_before_backup(source: Path, destination: Path):
        nonlocal injected, replacement_identity
        if Path(source) == output.resolve() and not injected:
            injected = True
            real_replace(output, displaced_preflight_directory)
            output.mkdir()
            (output / "late.txt").write_bytes(late_contents)
            replacement_identity = (output.stat().st_dev, output.stat().st_ino)
        return real_replace(source, destination)

    monkeypatch.setattr(
        processed_dataset_tool,
        "_replace_path",
        replace_destination_before_backup,
    )

    with pytest.raises((RuntimeError, ValueError), match="identity|destination|backup"):
        make_processed_dataset(dataset, output, mode="raw")

    assert injected
    assert output.is_dir()
    assert (output.stat().st_dev, output.stat().st_ino) == replacement_identity
    assert (output / "late.txt").read_bytes() == late_contents


def test_original_destination_is_restored_when_stage_replace_raises_after_move(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    original_identity = (output.stat().st_dev, output.stat().st_ino)
    real_replace = processed_dataset_tool._replace_path

    def move_stage_then_fail(source: Path, destination: Path):
        result = real_replace(source, destination)
        if Path(source).name == "dataset" and Path(destination) == output.resolve():
            raise OSError("injected post-move promotion failure")
        return result

    monkeypatch.setattr(processed_dataset_tool, "_replace_path", move_stage_then_fail)

    with pytest.raises(OSError, match="injected post-move promotion failure"):
        make_processed_dataset(dataset, output, mode="raw")

    assert output.is_dir()
    assert list(output.iterdir()) == []
    assert (output.stat().st_dev, output.stat().st_ino) == original_identity
    assert not list(tmp_path.glob(f".{output.name}.*"))


def test_post_move_restore_error_does_not_report_a_missing_backup(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    original_identity = (output.stat().st_dev, output.stat().st_ino)
    real_replace = processed_dataset_tool._replace_path
    backup_path = None
    restoration_attempted = False

    def fail_after_restoring_backup(source: Path, destination: Path):
        nonlocal backup_path, restoration_attempted
        source = Path(source)
        destination = Path(destination)
        if source == output.resolve():
            backup_path = destination
            return real_replace(source, destination)
        if source.name == "dataset" and destination == output.resolve():
            raise OSError("injected promotion failure")
        if backup_path is not None and source == backup_path and destination == output.resolve():
            restoration_attempted = True
            result = real_replace(source, destination)
            raise OSError("injected post-restore failure")
        return real_replace(source, destination)

    monkeypatch.setattr(
        processed_dataset_tool,
        "_replace_path",
        fail_after_restoring_backup,
    )

    with pytest.raises(OSError, match="injected promotion failure") as exc_info:
        make_processed_dataset(dataset, output, mode="raw")

    assert restoration_attempted
    assert backup_path is not None
    assert not backup_path.exists()
    assert str(backup_path) not in str(exc_info.value)
    assert output.is_dir()
    assert list(output.iterdir()) == []
    assert (output.stat().st_dev, output.stat().st_ino) == original_identity
    assert not list(tmp_path.glob(f".{output.name}.*"))


def test_recovery_cleanup_failure_preserves_original_promotion_error(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    original_identity = (output.stat().st_dev, output.stat().st_ino)
    real_rmdir = Path.rmdir
    failed_cleanup_root = None

    def fail_stage_promotion(source: Path, destination: Path):
        if Path(source).name == "dataset" and Path(destination) == output.resolve():
            raise OSError("injected promotion failure")
        return Path(source).replace(destination)

    def fail_backup_root_cleanup(path: Path):
        nonlocal failed_cleanup_root
        path = Path(path)
        if (
            path.parent == tmp_path.resolve()
            and path.name.startswith(f".{output.name}.backup.")
        ):
            failed_cleanup_root = path
            raise OSError("injected recovery cleanup failure")
        return real_rmdir(path)

    monkeypatch.setattr(processed_dataset_tool, "_replace_path", fail_stage_promotion)
    monkeypatch.setattr(Path, "rmdir", fail_backup_root_cleanup)

    with pytest.raises(RuntimeError) as exc_info:
        make_processed_dataset(dataset, output, mode="raw")

    assert failed_cleanup_root is not None
    assert failed_cleanup_root.is_dir()
    assert str(failed_cleanup_root) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, OSError)
    assert str(exc_info.value.__cause__) == "injected promotion failure"
    assert output.is_dir()
    assert list(output.iterdir()) == []
    assert (output.stat().st_dev, output.stat().st_ino) == original_identity


def test_cleanup_error_reports_existing_root_instead_of_deleted_backup(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    real_rmdir = Path.rmdir
    failed_cleanup_root = None

    def fail_backup_root_cleanup(path: Path):
        nonlocal failed_cleanup_root
        path = Path(path)
        if (
            path.parent == tmp_path.resolve()
            and path.name.startswith(f".{output.name}.backup.")
        ):
            failed_cleanup_root = path
            raise OSError("injected backup-root cleanup failure")
        return real_rmdir(path)

    monkeypatch.setattr(Path, "rmdir", fail_backup_root_cleanup)

    with pytest.raises(RuntimeError) as exc_info:
        make_processed_dataset(dataset, output, mode="raw")

    assert failed_cleanup_root is not None
    deleted_backup = failed_cleanup_root / "original-destination"
    assert not deleted_backup.exists()
    assert str(deleted_backup) not in str(exc_info.value)
    assert str(failed_cleanup_root) in str(exc_info.value)
    assert output.is_dir()
    assert (output / "augmentation_report.md").is_file()


def test_unvalidated_stage_replacement_is_not_published_as_success(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    output.mkdir()
    original_identity = (output.stat().st_dev, output.stat().st_ino)
    real_replace = processed_dataset_tool._replace_path
    injected = False

    def replace_validated_stage_before_promotion(source: Path, destination: Path):
        nonlocal injected
        if Path(source).name == "dataset" and Path(destination) == output.resolve():
            injected = True
            validated_stage = Path(source).with_name("validated-dataset")
            real_replace(source, validated_stage)
            Path(source).mkdir()
            (Path(source) / "unvalidated.txt").write_text(
                "must not be published",
                encoding="utf-8",
            )
        return real_replace(source, destination)

    monkeypatch.setattr(
        processed_dataset_tool,
        "_replace_path",
        replace_validated_stage_before_promotion,
    )

    with pytest.raises((RuntimeError, ValueError), match="identity|validat"):
        make_processed_dataset(dataset, output, mode="raw")

    assert injected
    assert output.is_dir()
    assert list(output.iterdir()) == []
    assert (output.stat().st_dev, output.stat().st_ino) == original_identity


def test_unvalidated_stage_replacement_is_removed_from_absent_destination(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    real_replace = processed_dataset_tool._replace_path
    injected = False

    def replace_validated_stage_before_promotion(source: Path, destination: Path):
        nonlocal injected
        if Path(source).name == "dataset" and Path(destination) == output.resolve():
            injected = True
            validated_stage = Path(source).with_name("validated-dataset")
            real_replace(source, validated_stage)
            Path(source).mkdir()
            (Path(source) / "unvalidated.txt").write_text(
                "must not remain at destination",
                encoding="utf-8",
            )
        return real_replace(source, destination)

    monkeypatch.setattr(
        processed_dataset_tool,
        "_replace_path",
        replace_validated_stage_before_promotion,
    )

    with pytest.raises((RuntimeError, ValueError), match="identity|validat"):
        make_processed_dataset(dataset, output, mode="raw")

    assert injected
    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.*"))


def test_post_publish_validation_failure_removes_absent_destination(
    tmp_path: Path,
    monkeypatch,
):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"
    real_validate = processed_dataset_tool._validate_processed_dataset
    published_validation_attempted = False

    def fail_after_published_validation(source, stage, *args, **kwargs):
        nonlocal published_validation_attempted
        result = real_validate(source, stage, *args, **kwargs)
        if Path(stage) == output.resolve():
            published_validation_attempted = True
            raise ValueError("injected post-publish validation failure")
        return result

    monkeypatch.setattr(
        processed_dataset_tool,
        "_validate_processed_dataset",
        fail_after_published_validation,
    )

    with pytest.raises(ValueError, match="injected post-publish validation failure"):
        make_processed_dataset(dataset, output, mode="raw")

    assert published_validation_attempted
    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.*"))


def test_validation_failure_does_not_publish_absent_destination(tmp_path: Path, monkeypatch):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"

    def fail_validation(*args, **kwargs):
        raise ValueError("injected validation failure")

    monkeypatch.setattr(processed_dataset_tool, "_validate_processed_dataset", fail_validation)

    with pytest.raises(ValueError, match="injected validation failure"):
        make_processed_dataset(dataset, output, mode="raw")

    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.*"))


def test_raw_jpeg_is_copied_byte_for_byte_and_reported_as_copy(tmp_path: Path):
    dataset = make_empty_yolo_source(tmp_path / "minimal")
    image_dir = dataset / "images" / "train"
    label_dir = dataset / "labels" / "train"
    source_image = image_dir / "ir_r1_base_air_000001.jpg"
    pixels = np.random.default_rng(17).integers(0, 256, size=(17, 19, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(source_image, quality=93, subsampling=0, progressive=True)
    (label_dir / "ir_r1_base_air_000001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    output = tmp_path / "raw"

    make_processed_dataset(dataset, output, mode="raw")

    target_image = output / "images" / "train" / source_image.name
    report = (output / "augmentation_report.md").read_text(encoding="utf-8")
    assert target_image.read_bytes() == source_image.read_bytes()
    assert "Output dataset: `.`" in report
    assert "### IR / raw" in report
    assert "- backend: copy" in report


def test_processed_dataset_uses_public_process_image_injection_seam(tmp_path: Path, monkeypatch):
    dataset = make_empty_yolo_source(tmp_path / "minimal")
    image_dir = dataset / "images" / "train"
    label_dir = dataset / "labels" / "train"
    image_path = image_dir / "ir_r1_base_air_000001.png"
    Image.new("L", (8, 8), 64).save(image_path)
    (label_dir / "ir_r1_base_air_000001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    def fail_processing(*args, **kwargs):
        raise RuntimeError("injected processing failure")

    monkeypatch.setattr("tools.make_processed_yolo_dataset.process_image", fail_processing)

    output = tmp_path / "processed"
    with pytest.raises(RuntimeError, match="injected processing failure"):
        make_processed_dataset(dataset, output, mode="brightness")

    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.*"))


def test_denoise_strength_modes_are_supported_and_recorded(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "denoise_light"

    summary = make_processed_dataset(dataset, output, mode="denoise_light")

    report = (output / "augmentation_report.md").read_text(encoding="utf-8")
    assert summary["mode"] == "denoise_light"
    assert "denoise_light" in report
    assert "median_filter_size: 3" in report


def test_processing_modes_and_backends_are_explicit():
    assert PROCESS_MODES == {
        "raw",
        "clahe",
        "denoise",
        "denoise_light",
        "denoise_medium",
        "denoise_strong",
        "sharpen",
        "brightness",
        "clahe_denoise",
    }
    assert processing_backend("raw") == "copy"
    assert processing_backend("clahe") == "opencv"
    assert processing_backend("clahe_denoise") == "opencv"
    assert processing_backend("denoise") == "pillow"
    with pytest.raises(ConfigError, match="unknown process mode"):
        processing_backend("not-a-mode")


def test_sensor_from_filename_recognizes_supported_prefixes():
    assert sensor_from_filename("ir_r1_base_air_000001.png") == "IR"
    assert sensor_from_filename(Path("SAR_R1_BASE_SEA_000001.PNG")) == "SAR"
    assert sensor_from_filename("visual_r1_base_air_000001.png") == "UNKNOWN"


def test_clahe_requires_opencv(monkeypatch):
    real_import = builtins.__import__
    monkeypatch.delitem(sys.modules, "cv2", raising=False)

    def blocked_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ConfigError, match="OpenCV"):
        process_image(Image.new("L", (8, 8), 64), "clahe", sensor="IR")


def test_sensor_presets_drive_different_clahe_parameters(monkeypatch):
    calls = []

    class FakeClahe:
        def apply(self, array):
            return array

    def create_clahe(*, clipLimit, tileGridSize):
        calls.append((clipLimit, tileGridSize))
        return FakeClahe()

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(createCLAHE=create_clahe))
    image = Image.new("L", (8, 8), 64)

    process_image(image, "clahe", sensor="IR")
    process_image(image, "clahe", sensor="SAR")

    assert get_process_parameters("clahe", "IR")["clip_limit"] == 2.0
    assert get_process_parameters("clahe", "SAR")["clip_limit"] == 1.5
    assert calls == [(2.0, (8, 8)), (1.5, (8, 8))]


@pytest.mark.parametrize("mode", ["clahe", "clahe_denoise"])
def test_clahe_preserves_rgba_alpha(monkeypatch, mode: str):
    class FakeClahe:
        def apply(self, array):
            return np.clip(array.astype(np.uint16) + 1, 0, 255).astype(np.uint8)

    fake_cv2 = SimpleNamespace(
        COLOR_RGB2LAB=1,
        COLOR_LAB2RGB=2,
        createCLAHE=lambda **kwargs: FakeClahe(),
        cvtColor=lambda array, code: array.copy(),
        split=lambda array: tuple(array[:, :, index] for index in range(array.shape[2])),
        merge=lambda channels: np.stack(channels, axis=2),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    array = np.zeros((6, 6, 4), dtype=np.uint8)
    array[:, :, :3] = 64
    array[:, :, 3] = np.arange(36, dtype=np.uint8).reshape(6, 6)
    image = Image.fromarray(array, mode="RGBA")

    processed = process_image(image, mode, sensor="IR")

    assert processed.mode == "RGBA"
    assert np.array_equal(np.asarray(processed)[:, :, 3], array[:, :, 3])


def test_clahe_does_not_hide_opencv_runtime_errors(monkeypatch):
    def create_clahe(**kwargs):
        raise RuntimeError("invalid OpenCV operation")

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(createCLAHE=create_clahe))

    with pytest.raises(RuntimeError, match="invalid OpenCV operation"):
        process_image(Image.new("L", (8, 8), 64), "clahe", sensor="IR")


def test_brightness_uses_sensor_default_and_explicit_override():
    image = Image.new("L", (4, 4), 100)

    ir = np.asarray(process_image(image, "brightness", sensor="IR"))
    sar = np.asarray(process_image(image, "brightness", sensor="SAR"))
    overridden = np.asarray(process_image(image, "brightness", sensor="SAR", brightness_factor=1.2))

    assert np.all(ir == 112)
    assert np.all(sar == 104)
    assert np.all(overridden == 120)


def test_tool_process_image_supports_legacy_raw_call():
    image = Image.new("L", (4, 4), 64)

    processed = process_image(image, "raw")

    assert processed is not image
    assert np.array_equal(np.asarray(processed), np.asarray(image))


def test_tool_process_image_supports_legacy_positional_brightness_override():
    image = Image.new("L", (4, 4), 100)

    processed = process_image(image, "brightness", 1.2)

    assert np.all(np.asarray(processed) == 120)


@pytest.mark.parametrize(
    "mode",
    ["denoise", "denoise_light", "denoise_medium", "denoise_strong", "sharpen", "brightness"],
)
def test_pillow_processing_preserves_rgba_alpha(mode: str):
    array = np.random.default_rng(29).integers(24, 232, size=(9, 9, 4), dtype=np.uint8)
    image = Image.fromarray(array, mode="RGBA")

    processed = process_image(image, mode, sensor="IR")

    assert processed.mode == "RGBA"
    assert np.array_equal(np.asarray(processed)[:, :, 3], array[:, :, 3])


@pytest.mark.parametrize("brightness_factor", [0.0, -1.0, float("inf"), float("nan")])
def test_brightness_override_must_be_positive_and_finite(brightness_factor: float):
    with pytest.raises(ConfigError, match="positive finite"):
        get_process_parameters("brightness", "IR", brightness_factor)


@pytest.mark.parametrize("brightness_factor", [True, np.bool_(True)])
def test_brightness_override_rejects_boolean(brightness_factor: object):
    with pytest.raises(ConfigError, match="positive finite"):
        get_process_parameters("brightness", "IR", brightness_factor)


def test_unknown_sensor_and_mode_are_rejected_for_processing():
    image = Image.new("L", (4, 4), 64)

    with pytest.raises(ConfigError, match="unsupported sensor"):
        process_image(image, "denoise", sensor="UNKNOWN")
    with pytest.raises(ConfigError, match="unknown process mode"):
        process_image(image, "not-a-mode", sensor="IR")
    with pytest.raises(ConfigError, match="unsupported sensor"):
        get_process_parameters("raw", "UNKNOWN")

    raw = process_image(image, "raw", sensor="UNKNOWN")
    assert raw is not image
    assert np.array_equal(np.asarray(raw), np.asarray(image))


def test_modality_specific_processing_keeps_ir_raw_and_processes_sar(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    sar_image_path = next((dataset / "images" / "train").glob("sar_*.png"))
    ir_image_path = next((dataset / "images" / "train").glob("ir_*.png"))
    sar_array = np.zeros((16, 16), dtype=np.uint8)
    sar_array[8, 8] = 255
    Image.fromarray(sar_array).save(sar_image_path)
    updated_hash = hashlib.sha256(sar_image_path.read_bytes()).hexdigest()
    csv_path = dataset / "split_manifest.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    for row in rows:
        if row["filename"] == sar_image_path.name:
            row["image_sha256"] = updated_hash
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path = dataset / "split_manifest.json"
    source_manifest = json.loads(json_path.read_text(encoding="utf-8"))
    for entries in source_manifest["splits"].values():
        for entry in entries:
            if Path(entry["image_path"]).name == sar_image_path.name:
                entry["image_sha256"] = updated_hash
    json_path.write_text(json.dumps(source_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    output = tmp_path / "sar_denoise"
    summary = make_processed_dataset(dataset, output, mode="raw", ir_mode="raw", sar_mode="denoise")

    out_sar = np.asarray(Image.open(output / "images" / "train" / sar_image_path.name))
    out_ir = np.asarray(Image.open(output / "images" / "train" / ir_image_path.name))
    src_sar = np.asarray(Image.open(sar_image_path))
    src_ir = np.asarray(Image.open(ir_image_path))
    assert summary["effective_modes"] == {"IR": "raw", "SAR": "denoise"}
    assert np.array_equal(out_ir, src_ir)
    assert not np.array_equal(out_sar, src_sar)


def test_process_image_denoise_strengths_use_different_parameters():
    image = Image.fromarray(np.eye(9, dtype=np.uint8) * 255)

    light = np.asarray(process_image(image, "denoise_light", sensor="IR"))
    strong = np.asarray(process_image(image, "denoise_strong", sensor="SAR"))

    assert not np.array_equal(light, strong)


def test_report_records_backend_and_sensor_specific_parameters(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "brightness"

    make_processed_dataset(dataset, output, mode="brightness")

    report = (output / "augmentation_report.md").read_text(encoding="utf-8")
    assert "### IR / brightness" in report
    assert "### SAR / brightness" in report
    assert report.count("- backend: pillow") == 2
    assert "- factor: 1.12" in report
    assert "- factor: 1.05" in report


def test_scene_manifest_has_expected_fields(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "scene_manifest.csv"

    rows = build_scene_manifest(dataset, output, process_version="raw")

    with output.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header == ["image_path", "split", "scene_label", "sensor_type", "process_version"]
    assert rows
    assert {row["process_version"] for row in rows} == {"raw"}


def test_incremental_manifest_uses_existing_splits_and_class_ids(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "incremental_split_manifest.csv"

    rows = build_incremental_manifest(dataset, output)

    assert rows
    assert {row["stage"] for row in rows} <= {"base_train", "base_val", "base_test"}
    assert all(row["class_ids"] == "0" for row in rows)


def test_incremental_manifest_rejects_missing_label(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    label = next((dataset / "labels").rglob("*.txt"))
    label.unlink()

    with pytest.raises(InputError, match=label.name):
        build_incremental_manifest(dataset, tmp_path / "incremental.csv")


def test_split_manifest_csv_matches_json_counts(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    manifest = json.loads((dataset / "split_manifest.json").read_text(encoding="utf-8"))
    with (dataset / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == sum(manifest["counts"].values())
    assert {"image_path", "label_path", "split", "sensor_type", "scene_label"}.issubset(rows[0])


def test_dataset_optional_transform_can_return_normalized_chw_array(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)

    default_sample = MultiModalManifestDataset(dataset / "split_manifest.csv")[0]
    transformed_sample = MultiModalManifestDataset(
        dataset / "split_manifest.csv",
        transform=pil_to_chw_float32,
    )[0]

    assert isinstance(default_sample["image"], Image.Image)
    image = transformed_sample["image"]
    assert isinstance(image, np.ndarray)
    assert image.dtype == np.float32
    assert image.shape == (3, 16, 16)
    assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0


def test_dataset_accepts_present_empty_label_file(tmp_path: Path):
    label = tmp_path / "empty.txt"
    label.write_text("", encoding="utf-8")
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    labels = dataset._read_detection_labels({"label_path": label.name})

    assert labels.shape == (0, 5)
    assert labels.dtype == np.float32


@pytest.mark.parametrize(
    "content, message",
    [
        ("0 0.5 0.5 0.2\n", "expected 5 columns"),
        ("x 0.5 0.5 0.2 0.2\n", "class id"),
        ("0 nan 0.5 0.2 0.2\n", "finite"),
        ("0 1.2 0.5 0.2 0.2\n", "outside image bounds"),
    ],
)
def test_dataset_rejects_malformed_labels(tmp_path: Path, content: str, message: str):
    label = tmp_path / "bad.txt"
    label.write_text(content, encoding="utf-8")
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    with pytest.raises(InputError, match=message):
        dataset._read_detection_labels({"label_path": label.name})


def test_dataset_rejects_missing_label(tmp_path: Path):
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    with pytest.raises(InputError, match="missing.txt"):
        dataset._read_detection_labels({"label_path": "missing.txt"})


def test_classification_dataset_rejects_unknown_scene(tmp_path: Path):
    image = tmp_path / "ir_r1_base_unknown_000001.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(image)
    manifest = tmp_path / "scene.csv"
    manifest.write_text(
        "image_path,scene_label,sensor_type,split\n"
        f"{image.name},unknown,IR,test\n",
        encoding="utf-8",
    )

    dataset = MultiModalManifestDataset(manifest, mode="classification")

    with pytest.raises(InputError, match=rf"unknown scene_label .*{manifest.name}"):
        dataset[0]


def test_canonical_base_split_is_path_free_and_frozen():
    config = yaml.safe_load((ROOT / "configs/data_split_v1.yaml").read_text(encoding="utf-8"))
    with (ROOT / config["canonical_manifest"]).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 750
    assert Counter(row["split"] for row in rows) == Counter({"train": 540, "val": 104, "test": 106})
    assert len({row["filename"] for row in rows}) == 750
    assert all(Path(row["filename"]).name == row["filename"] for row in rows)
    assert all(len(row["image_sha256"]) == 64 and len(row["label_sha256"]) == 64 for row in rows)


def test_split_and_downstream_manifests_use_relative_paths(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    scene = tmp_path / "docs" / "scene.csv"
    incremental = tmp_path / "docs" / "incremental.csv"

    build_scene_manifest(dataset, scene, process_version="raw")
    build_incremental_manifest(dataset, incremental)

    with (dataset / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        split_row = next(csv.DictReader(handle))
    with scene.open(newline="", encoding="utf-8") as handle:
        scene_row = next(csv.DictReader(handle))
    with incremental.open(newline="", encoding="utf-8") as handle:
        incremental_row = next(csv.DictReader(handle))

    assert not Path(split_row["image_path"]).is_absolute()
    assert not Path(split_row["label_path"]).is_absolute()
    assert not Path(scene_row["image_path"]).is_absolute()
    assert not Path(incremental_row["image_path"]).is_absolute()
    assert not Path(incremental_row["label_path"]).is_absolute()
    assert MultiModalManifestDataset(scene, mode="classification")[0]["image"].size == (16, 16)
    assert MultiModalManifestDataset(incremental, mode="detection")[0]["labels"].shape[1] == 5


def test_dataset_keeps_absolute_manifest_path_compatibility(tmp_path: Path):
    image = tmp_path / "ir_r1_base_air_000001.png"
    label = tmp_path / "ir_r1_base_air_000001.txt"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(image)
    label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    manifest = tmp_path / "absolute.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label_path", "split"])
        writer.writeheader()
        writer.writerow({"image_path": str(image.resolve()), "label_path": str(label.resolve()), "split": "train"})

    sample = MultiModalManifestDataset(manifest, mode="detection")[0]

    assert sample["image"].size == (8, 8)
    assert sample["labels"].shape == (1, 5)
