"""Create a reproducible YOLO directory without modifying source data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import stat
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from common.errors import AgentError
from tools.audit_dataset import IMAGE_SUFFIXES, audit_dataset, parse_sensor_scene, read_classes


SUCCESS_METADATA_NAMES = ("dataset.yaml", "split_manifest.json", "split_manifest.csv")


@dataclass(frozen=True)
class DatasetRecord:
    stem: str
    image: Path
    label: Path
    sensor: str
    scene: str
    numeric_id: int


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[DatasetRecord, ...]
    val: tuple[DatasetRecord, ...]
    test: tuple[DatasetRecord, ...]


def load_records(source: str | Path) -> tuple[list[DatasetRecord], list[str]]:
    root = Path(source).resolve()
    classes = read_classes(root)
    records: list[DatasetRecord] = []
    for image in sorted(path for path in root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        parts = image.stem.lower().split("_")
        sensor, scene = parse_sensor_scene(image.stem)
        if len(parts) < 5 or sensor == "unknown" or scene == "unknown":
            raise ValueError(f"unsupported filename schema: {image.name}")
        try:
            numeric_id = int(parts[-1])
        except ValueError as exc:
            raise ValueError(f"filename has no numeric ID: {image.name}") from exc
        label = root / f"{image.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"missing label: {label}")
        records.append(DatasetRecord(image.stem, image, label, sensor, scene, numeric_id))
    return records, classes


def _allocation(count: int) -> tuple[int, int, int]:
    if count < 3:
        return count, 0, 0
    val = max(1, round(count * 0.15))
    test = max(1, round(count * 0.15))
    train = count - val - test
    if train < 1:
        train, val, test = 1, 1, count - 2
    return train, val, test


def split_records(records: Sequence[DatasetRecord], seed: int, group_span: int = 10) -> DatasetSplit:
    if group_span <= 0:
        raise ValueError("group_span must be positive")
    strata: dict[tuple[str, str], dict[int, list[DatasetRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        strata[(record.sensor, record.scene)][record.numeric_id // group_span].append(record)

    buckets: dict[str, list[DatasetRecord]] = {"train": [], "val": [], "test": []}
    for stratum in sorted(strata):
        groups = sorted(strata[stratum].items())
        stable_offset = int(hashlib.sha256("|".join(stratum).encode()).hexdigest()[:8], 16)
        random.Random(seed + stable_offset).shuffle(groups)
        train_count, val_count, _ = _allocation(len(groups))
        assignments = (
            ("train", groups[:train_count]),
            ("val", groups[train_count:train_count + val_count]),
            ("test", groups[train_count + val_count:]),
        )
        for split_name, assigned_groups in assignments:
            for _, group_records in assigned_groups:
                buckets[split_name].extend(group_records)

    result = DatasetSplit(*(
        tuple(sorted(buckets[name], key=lambda record: record.stem))
        for name in ("train", "val", "test")
    ))
    _validate_split(result, group_span)
    return result


def split_records_from_manifest(
    records: Sequence[DatasetRecord],
    manifest_path: str | Path,
    group_span: int = 10,
) -> DatasetSplit:
    """Assign records from a path-free canonical manifest and verify identities."""
    if group_span <= 0:
        raise ValueError("group_span must be positive")
    path = Path(manifest_path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "filename", "split", "group", "sensor_type", "scene_label", "image_sha256", "label_sha256"
    }
    if not rows:
        raise ValueError("canonical split manifest is empty")
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"canonical split manifest missing columns: {sorted(missing_columns)}")

    records_by_name = {record.image.name: record for record in records}
    if len(records_by_name) != len(records):
        raise ValueError("source dataset contains duplicate image filenames")
    row_names = [row["filename"] for row in rows]
    if len(set(row_names)) != len(row_names):
        raise ValueError("canonical split manifest contains duplicate filenames")
    missing_files = sorted(set(row_names) - set(records_by_name))
    extra_files = sorted(set(records_by_name) - set(row_names))
    if missing_files:
        raise ValueError(f"source dataset missing canonical files: {missing_files}")
    if extra_files:
        raise ValueError(f"source dataset has extra files: {extra_files}")

    buckets: dict[str, list[DatasetRecord]] = {"train": [], "val": [], "test": []}
    for row in rows:
        filename = row["filename"]
        record = records_by_name[filename]
        split_name = row["split"]
        if split_name not in buckets:
            raise ValueError(f"{filename}: invalid split {split_name!r}")
        expected_identity = {
            "group": str(record.numeric_id // group_span),
            "sensor_type": record.sensor.upper(),
            "scene_label": record.scene,
        }
        for field, actual in expected_identity.items():
            if row[field] != actual:
                raise ValueError(f"{filename}: {field} mismatch: expected {actual!r}, got {row[field]!r}")
        if row["image_sha256"].lower() != _sha256(record.image):
            raise ValueError(f"{filename}: image_sha256 mismatch")
        if row["label_sha256"].lower() != _sha256(record.label):
            raise ValueError(f"{filename}: label_sha256 mismatch")
        buckets[split_name].append(record)

    result = DatasetSplit(*(
        tuple(sorted(buckets[name], key=lambda record: record.stem))
        for name in ("train", "val", "test")
    ))
    _validate_split(result, group_span)
    return result


def _validate_split(split: DatasetSplit, group_span: int) -> None:
    stem_sets = [{record.stem for record in values} for values in (split.train, split.val, split.test)]
    group_sets = [
        {(record.sensor, record.scene, record.numeric_id // group_span) for record in values}
        for values in (split.train, split.val, split.test)
    ]
    for left in range(3):
        for right in range(left + 1, 3):
            if stem_sets[left] & stem_sets[right]:
                raise RuntimeError("sample leakage detected between splits")
            if group_sets[left] & group_sets[right]:
                raise RuntimeError("group leakage detected between splits")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lstat_if_exists(path: Path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _is_reparse_point(path: Path) -> bool:
    metadata = path.lstat()
    reparse_attribute = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(metadata, "st_file_attributes", 0) & reparse_attribute)


def _metadata_is_link_or_reparse(path: Path, metadata) -> bool:
    return stat.S_ISLNK(metadata.st_mode) or _is_reparse_point(path)


def _validate_output_directory(directory: Path, output_root: Path) -> None:
    metadata = _lstat_if_exists(directory)
    if metadata is None:
        raise ValueError(f"{directory}: unsafe output directory is missing")
    if _metadata_is_link_or_reparse(directory, metadata):
        raise ValueError(f"{directory}: unsafe output directory link or reparse point")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"{directory}: unsafe output directory is not a directory")
    resolved = directory.resolve(strict=True)
    if resolved != output_root and not resolved.is_relative_to(output_root):
        raise ValueError(f"{directory}: unsafe output directory escapes {output_root}")


def _prepare_output_root(output: str | Path) -> Path:
    requested = Path(output).absolute()
    metadata = _lstat_if_exists(requested)
    if metadata is None:
        requested.mkdir(parents=True)
    elif _metadata_is_link_or_reparse(requested, metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"{requested}: unsafe output directory root")
    output_root = requested.resolve(strict=True)
    _validate_output_directory(requested, output_root)
    return output_root


def _ensure_safe_output_directory(directory: Path, output_root: Path) -> None:
    directory = directory.absolute()
    try:
        relative = directory.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"{directory}: unsafe output directory escapes {output_root}") from exc

    current = output_root
    _validate_output_directory(current, output_root)
    for component in relative.parts:
        current = current / component
        metadata = _lstat_if_exists(current)
        if metadata is None:
            current.mkdir()
        _validate_output_directory(current, output_root)


def _preflight_success_metadata(output_root: Path) -> tuple[Path, ...]:
    metadata_paths = tuple(output_root / name for name in SUCCESS_METADATA_NAMES)
    existing: list[Path] = []
    for path in metadata_paths:
        metadata = _lstat_if_exists(path)
        if metadata is None:
            continue
        if _metadata_is_link_or_reparse(path, metadata) or not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"{path}: metadata must be a regular file")
        existing.append(path)
    for path in existing:
        path.unlink()
    return metadata_paths


def _validate_destination(source: Path, destination: Path, source_hash: str | None = None) -> None:
    metadata = _lstat_if_exists(destination)
    if metadata is None:
        raise ValueError(f"{destination}: destination is missing")
    if _metadata_is_link_or_reparse(destination, metadata) or not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{destination}: destination is not a regular file")
    expected_hash = source_hash or _sha256(source)
    actual_hash = _sha256(destination)
    if actual_hash != expected_hash:
        materialized_kind = "image" if destination.suffix.lower() in IMAGE_SUFFIXES else "label"
        raise ValueError(
            f"{destination}: materialized {materialized_kind} hash mismatch "
            f"(source {expected_hash}, destination {actual_hash})"
        )


def _validate_source(source: Path) -> None:
    try:
        metadata = source.stat()
    except FileNotFoundError as exc:
        raise ValueError(f"{source}: source is missing") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{source}: source is not a regular file")


def _validate_independent_destination(
    source: Path,
    destination: Path,
    source_hash: str | None = None,
) -> None:
    _validate_source(source)
    _validate_destination(source, destination, source_hash)
    if source.samefile(destination):
        raise ValueError(f"{destination}: destination is not independent from source {source}")


def _migrate_hard_link(source: Path, destination: Path, source_hash: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        shutil.copy2(source, temporary)
        _validate_independent_destination(source, temporary, source_hash)
        temporary.replace(destination)
        temporary = None
        _validate_independent_destination(source, destination, source_hash)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _copy_or_verify(source: Path, destination: Path) -> str:
    _validate_source(source)
    source_hash = _sha256(source)
    if _lstat_if_exists(destination) is not None:
        _validate_destination(source, destination, source_hash)
        if source.samefile(destination):
            _migrate_hard_link(source, destination, source_hash)
            return "copy"
        return "verified"
    shutil.copy2(source, destination)
    _validate_independent_destination(source, destination, source_hash)
    return "copy"


def _atomic_write_text(destination: Path, content: str, newline: str | None = None) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline=newline,
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        metadata = temporary.lstat()
        if _metadata_is_link_or_reparse(temporary, metadata) or not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"{temporary}: metadata temporary file is not a regular file")
        temporary.replace(destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _remove_regular_metadata(metadata_paths: Sequence[Path]) -> None:
    for path in metadata_paths:
        metadata = _lstat_if_exists(path)
        if metadata is None:
            continue
        if not _metadata_is_link_or_reparse(path, metadata) and stat.S_ISREG(metadata.st_mode):
            path.unlink()


def materialize_dataset(
    split: DatasetSplit,
    classes: Sequence[str],
    output: str | Path,
    seed: int,
    group_span: int,
    split_version: str | None = None,
    canonical_manifest: str | None = None,
) -> dict:
    output_root = _prepare_output_root(output)
    metadata_paths = _preflight_success_metadata(output_root)
    methods: dict[str, int] = defaultdict(int)
    entries: dict[str, list[dict]] = {}
    csv_rows: list[dict[str, str | int]] = []
    counts: dict[str, int] = {}
    intended_files: list[tuple[Path, Path]] = []
    for split_name, records in (("train", split.train), ("val", split.val), ("test", split.test)):
        image_dir = output_root / "images" / split_name
        label_dir = output_root / "labels" / split_name
        _ensure_safe_output_directory(image_dir, output_root)
        _ensure_safe_output_directory(label_dir, output_root)
        entries[split_name] = []
        counts[split_name] = len(records)
        for record in records:
            image_target = image_dir / record.image.name
            label_target = label_dir / record.label.name
            methods[_copy_or_verify(record.image, image_target)] += 1
            methods[_copy_or_verify(record.label, label_target)] += 1
            intended_files.extend(((record.image, image_target), (record.label, label_target)))
            entry = {
                "stem": record.stem,
                "sensor": record.sensor,
                "scene": record.scene,
                "group": record.numeric_id // group_span,
                "image_sha256": _sha256(record.image),
                "label_sha256": _sha256(record.label),
                "image_path": image_target.relative_to(output_root).as_posix(),
                "label_path": label_target.relative_to(output_root).as_posix(),
                "split": split_name,
            }
            entries[split_name].append(entry)
            csv_rows.append({
                "image_path": image_target.relative_to(output_root).as_posix(),
                "label_path": label_target.relative_to(output_root).as_posix(),
                "filename": image_target.name,
                "split": split_name,
                "sensor_type": record.sensor.upper(),
                "scene_label": record.scene,
                "group": record.numeric_id // group_span,
                "image_sha256": entry["image_sha256"],
                "label_sha256": entry["label_sha256"],
            })

    for source, destination in intended_files:
        _validate_independent_destination(source, destination)

    dataset_yaml = {
        "path": str(output_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(classes)},
    }
    manifest = {
        "seed": seed,
        "group_span": group_span,
        "split_version": split_version,
        "canonical_manifest": canonical_manifest,
        "counts": counts,
        "classes": list(classes),
        "materialization": dict(methods),
        "splits": entries,
    }
    fieldnames = [
        "image_path",
        "label_path",
        "filename",
        "split",
        "sensor_type",
        "scene_label",
        "group",
        "image_sha256",
        "label_sha256",
    ]
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(csv_rows)
    metadata_contents = (
        yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False),
        json.dumps(manifest, ensure_ascii=False, indent=2),
        csv_buffer.getvalue(),
    )
    _ensure_safe_output_directory(output_root, output_root)
    try:
        for path, content in zip(metadata_paths, metadata_contents):
            _atomic_write_text(path, content, newline="" if path.suffix == ".csv" else None)
    except BaseException:
        _remove_regular_metadata(metadata_paths)
        raise
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a grouped, leakage-aware YOLO dataset")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--group-span", type=int, default=10)
    parser.add_argument("--split-manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        report = audit_dataset(args.source)
        if not report.valid:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            return 2
        records, classes = load_records(args.source)
        if args.split_manifest is not None:
            split = split_records_from_manifest(records, args.split_manifest, args.group_span)
            split_version = args.split_manifest.stem
            canonical_manifest = str(args.split_manifest)
        else:
            split = split_records(records, args.seed, args.group_span)
            split_version = None
            canonical_manifest = None
        manifest = materialize_dataset(
            split,
            classes,
            args.output,
            args.seed,
            args.group_span,
            split_version=split_version,
            canonical_manifest=canonical_manifest,
        )
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "output": str(args.output.resolve()), **manifest["counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
