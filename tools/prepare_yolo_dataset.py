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


@dataclass(frozen=True)
class SourceSnapshot:
    path: Path
    identity: tuple[int, int]
    size: int
    mtime_ns: int
    sha256: str


def _validate_record_identities(records: Sequence[DatasetRecord]) -> None:
    records_by_stem: dict[str, DatasetRecord] = {}
    for record in records:
        stem_identity = record.stem.casefold()
        if record.image.stem != record.stem or record.label.stem != record.stem:
            raise ValueError(
                f"ambiguous stem identity requires exact case for {record.image.name}: "
                f"record={record.stem!r}, image={record.image.stem!r}, label={record.label.stem!r}"
            )
        prior = records_by_stem.get(stem_identity)
        if prior is not None:
            raise ValueError(
                f"duplicate stem identity {record.stem!r}: "
                f"{prior.image.name!r} and {record.image.name!r}"
            )
        records_by_stem[stem_identity] = record


def load_records(source: str | Path) -> tuple[list[DatasetRecord], list[str]]:
    root = Path(source).resolve()
    classes = read_classes(root)
    records: list[DatasetRecord] = []
    images = sorted(path for path in root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    images_by_stem: dict[str, list[Path]] = defaultdict(list)
    for image in images:
        images_by_stem[image.stem.casefold()].append(image)
    duplicate_stems = [paths for paths in images_by_stem.values() if len(paths) > 1]
    if duplicate_stems:
        names = [path.name for paths in duplicate_stems for path in paths]
        raise ValueError(f"duplicate image stem identities: {names}")
    labels_by_stem: dict[str, list[Path]] = defaultdict(list)
    for label in root.iterdir():
        if label.suffix.lower() == ".txt" and label.name.casefold() != "classes.txt":
            labels_by_stem[label.stem.casefold()].append(label)
    duplicate_label_stems = [paths for paths in labels_by_stem.values() if len(paths) > 1]
    if duplicate_label_stems:
        names = [path.name for paths in duplicate_label_stems for path in paths]
        raise ValueError(f"duplicate label stem identities: {names}")
    for image in images:
        parts = image.stem.lower().split("_")
        sensor, scene = parse_sensor_scene(image.stem)
        if len(parts) < 5 or sensor == "unknown" or scene == "unknown":
            raise ValueError(f"unsupported filename schema: {image.name}")
        try:
            numeric_id = int(parts[-1])
        except ValueError as exc:
            raise ValueError(f"filename has no numeric ID: {image.name}") from exc
        label_matches = labels_by_stem.get(image.stem.casefold(), [])
        if not label_matches:
            raise FileNotFoundError(f"missing label: {root / f'{image.stem}.txt'}")
        label = label_matches[0]
        if label.stem != image.stem:
            raise ValueError(
                f"image/label stem case mismatch: image={image.stem!r}, label={label.stem!r}"
            )
        records.append(DatasetRecord(image.stem, image, label, sensor, scene, numeric_id))
    _validate_record_identities(records)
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
    _validate_record_identities(records)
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
    _validate_record_identities(records)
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


def _path_variants(path: str | Path) -> tuple[Path, Path]:
    requested = Path(path).absolute()
    try:
        resolved = requested.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{requested}: unable to resolve path safely") from exc
    return requested, resolved


def paths_overlap(left: str | Path, right: str | Path) -> bool:
    """Return whether two requested paths share an identity or tree boundary."""
    left_requested, left_resolved = _path_variants(left)
    right_requested, right_resolved = _path_variants(right)
    for left_path in (left_requested, left_resolved):
        for right_path in (right_requested, right_resolved):
            if (
                left_path == right_path
                or left_path.is_relative_to(right_path)
                or right_path.is_relative_to(left_path)
            ):
                return True
    try:
        return left_requested.samefile(right_requested)
    except (FileNotFoundError, OSError):
        return False


def path_aliases_tree_member(path: str | Path, tree_root: str | Path) -> bool:
    """Detect an existing hardlink alias to a member without following tree reparses."""
    candidate = Path(path).absolute()
    if _lstat_if_exists(candidate) is None:
        return False
    root = Path(tree_root).absolute()
    if _lstat_if_exists(root) is None:
        return False
    pending = [root]
    while pending:
        current = pending.pop()
        metadata = _lstat_if_exists(current)
        if metadata is None or _metadata_is_link_or_reparse(current, metadata):
            continue
        try:
            if candidate.samefile(current):
                return True
        except (FileNotFoundError, OSError):
            continue
        if stat.S_ISDIR(metadata.st_mode):
            try:
                pending.extend(current.iterdir())
            except (FileNotFoundError, OSError):
                continue
    return False


def _validate_existing_path_chain(path: Path) -> None:
    current = path.absolute()
    existing: list[Path] = []
    while True:
        metadata = _lstat_if_exists(current)
        if metadata is not None:
            existing.append(current)
        if current.parent == current:
            break
        current = current.parent
    for component in reversed(existing):
        metadata = component.lstat()
        if _metadata_is_link_or_reparse(component, metadata):
            raise ValueError(f"{component}: unsafe output path link or reparse point")


def _preflight_materialization_paths(split: DatasetSplit, output: str | Path) -> None:
    output_path = Path(output).absolute()
    source_directories = {
        source.parent.absolute()
        for records in (split.train, split.val, split.test)
        for record in records
        for source in (record.image, record.label)
    }
    for source_directory in source_directories:
        if paths_overlap(source_directory, output_path):
            raise ValueError(
                f"source and output trees overlap: source {source_directory}, output {output_path}"
            )
    _validate_existing_path_chain(output_path.parent)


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


def _preflight_output_directory(directory: Path, output_root: Path) -> None:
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
            break
        _validate_output_directory(current, output_root)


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
    for path in metadata_paths:
        metadata = _lstat_if_exists(path)
        if metadata is None:
            continue
        if _metadata_is_link_or_reparse(path, metadata) or not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"{path}: metadata must be a regular file")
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
    metadata = _lstat_if_exists(source)
    if metadata is None:
        exc = FileNotFoundError(source)
        raise ValueError(f"{source}: source is missing") from exc
    if _metadata_is_link_or_reparse(source, metadata) or not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{source}: source is not a regular file")


def _file_identity(path: Path) -> tuple[int, int]:
    metadata = path.lstat()
    return metadata.st_dev, metadata.st_ino


def _source_snapshot_state(metadata) -> tuple[tuple[int, int], int, int]:
    return (
        (metadata.st_dev, metadata.st_ino),
        metadata.st_size,
        metadata.st_mtime_ns,
    )


def _capture_source_snapshot(source: Path) -> SourceSnapshot:
    source_path = source.absolute()
    _validate_source(source_path)
    before = source_path.lstat()
    before_state = _source_snapshot_state(before)
    digest = _sha256(source_path)
    _validate_source(source_path)
    after = source_path.lstat()
    if _source_snapshot_state(after) != before_state:
        raise ValueError(f"{source_path}: source snapshot changed while hashing")
    return SourceSnapshot(
        path=source_path,
        identity=before_state[0],
        size=before_state[1],
        mtime_ns=before_state[2],
        sha256=digest,
    )


def _validate_source_snapshot(snapshot: SourceSnapshot) -> None:
    _validate_source(snapshot.path)
    before = snapshot.path.lstat()
    expected_state = (snapshot.identity, snapshot.size, snapshot.mtime_ns)
    if _source_snapshot_state(before) != expected_state:
        raise ValueError(f"{snapshot.path}: source snapshot identity changed")
    digest = _sha256(snapshot.path)
    _validate_source(snapshot.path)
    after = snapshot.path.lstat()
    if _source_snapshot_state(after) != expected_state:
        raise ValueError(f"{snapshot.path}: source snapshot identity changed while reading")
    if digest != snapshot.sha256:
        raise ValueError(f"{snapshot.path}: source snapshot content changed")


def _restricted_source_snapshots(
    records: Sequence[DatasetRecord],
) -> tuple[dict[Path, SourceSnapshot], frozenset[tuple[int, int]]]:
    snapshots: dict[Path, SourceSnapshot] = {}
    for record in records:
        for source in (record.image, record.label):
            key = source.absolute()
            if key not in snapshots:
                snapshots[key] = _capture_source_snapshot(source)
    identities = frozenset(snapshot.identity for snapshot in snapshots.values())
    return snapshots, identities


def _validate_independent_destination(
    source: Path,
    destination: Path,
    source_hash: str | None = None,
    restricted_identities: frozenset[tuple[int, int]] | None = None,
) -> None:
    _validate_source(source)
    _validate_destination(source, destination, source_hash)
    forbidden = restricted_identities or frozenset({_file_identity(source)})
    if _file_identity(destination) in forbidden:
        raise ValueError(f"{destination}: destination is not independent from restricted source data")


def _migrate_hard_link(
    source: Path,
    destination: Path,
    source_hash: str,
    restricted_identities: frozenset[tuple[int, int]],
) -> None:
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
        _validate_independent_destination(source, temporary, source_hash, restricted_identities)
        temporary.replace(destination)
        temporary = None
        _validate_independent_destination(source, destination, source_hash, restricted_identities)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _copy_or_verify(
    source: Path,
    destination: Path,
    restricted_identities: frozenset[tuple[int, int]] | None = None,
    source_snapshot: SourceSnapshot | None = None,
) -> str:
    source_requested, source_resolved = _path_variants(source)
    destination_requested, destination_resolved = _path_variants(destination)
    if source_requested == destination_requested or source_resolved == destination_resolved:
        raise ValueError(f"source and destination are the same path: {source_requested}")
    snapshot = source_snapshot or _capture_source_snapshot(source)
    _validate_source_snapshot(snapshot)
    forbidden = restricted_identities or frozenset({snapshot.identity})
    source_hash = snapshot.sha256
    if _lstat_if_exists(destination) is not None:
        _validate_destination(source, destination, source_hash)
        if _file_identity(destination) in forbidden:
            _migrate_hard_link(source, destination, source_hash, forbidden)
            return "copy"
        return "verified"
    shutil.copy2(source, destination)
    _validate_independent_destination(source, destination, source_hash, forbidden)
    return "copy"


def _success_metadata_identity(path: Path) -> tuple[int, int]:
    metadata = _lstat_if_exists(path)
    if metadata is None:
        raise ValueError(f"{path}: success metadata is missing")
    if _metadata_is_link_or_reparse(path, metadata) or not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{path}: success metadata must be a regular file")
    return metadata.st_dev, metadata.st_ino


def _atomic_write_text(
    destination: Path,
    content: str,
    newline: str | None = None,
) -> tuple[int, int]:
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
        temporary_identity = _success_metadata_identity(temporary)
        temporary.replace(destination)
        temporary = None
        if _success_metadata_identity(destination) != temporary_identity:
            raise ValueError(f"{destination}: success metadata identity changed during publication")
        return temporary_identity
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _remove_regular_metadata(metadata_paths: Sequence[Path]) -> None:
    for path in metadata_paths:
        metadata = _lstat_if_exists(path)
        if metadata is None:
            continue
        if _metadata_is_link_or_reparse(path, metadata) or stat.S_ISREG(metadata.st_mode):
            path.unlink()


def _validate_success_metadata(
    metadata_by_name: dict[str, Path],
    expected_identities: dict[str, tuple[int, int]],
    expected_contents: dict[str, str],
    expected_dataset_yaml: dict[str, object],
    expected_manifest: dict[str, object],
    csv_fieldnames: Sequence[str],
    expected_csv_rows: Sequence[dict[str, str | int]],
) -> None:
    actual_contents: dict[str, str] = {}
    for name in SUCCESS_METADATA_NAMES:
        path = metadata_by_name[name]
        if _success_metadata_identity(path) != expected_identities[name]:
            raise ValueError(f"{path}: success metadata identity changed after publication")
        try:
            content = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"{path}: unable to read success metadata") from exc
        normalized_content = content.replace("\r\n", "\n").replace("\r", "\n")
        normalized_expected = expected_contents[name].replace("\r\n", "\n").replace("\r", "\n")
        if normalized_content != normalized_expected:
            raise ValueError(f"{path}: success metadata content changed after publication")
        actual_contents[name] = normalized_content

    dataset_yaml_path = metadata_by_name["dataset.yaml"]
    try:
        actual_dataset_yaml = yaml.safe_load(actual_contents["dataset.yaml"])
    except (RecursionError, yaml.YAMLError) as exc:
        raise ValueError(f"{dataset_yaml_path}: invalid dataset.yaml metadata structure") from exc
    if actual_dataset_yaml != expected_dataset_yaml:
        raise ValueError(f"{dataset_yaml_path}: dataset.yaml metadata does not match the plan")

    json_path = metadata_by_name["split_manifest.json"]
    try:
        actual_manifest = json.loads(actual_contents["split_manifest.json"])
    except (RecursionError, json.JSONDecodeError) as exc:
        raise ValueError(f"{json_path}: invalid JSON metadata structure") from exc
    if actual_manifest != expected_manifest:
        raise ValueError(f"{json_path}: JSON metadata paths, counts, or hashes do not match the plan")

    csv_path = metadata_by_name["split_manifest.csv"]
    try:
        reader = csv.DictReader(io.StringIO(actual_contents["split_manifest.csv"], newline=""))
        actual_fieldnames = reader.fieldnames
        actual_rows = list(reader)
    except csv.Error as exc:
        raise ValueError(f"{csv_path}: invalid CSV metadata structure") from exc
    if actual_fieldnames != list(csv_fieldnames):
        raise ValueError(f"{csv_path}: CSV metadata fields do not match the plan")
    normalized_expected_rows = [
        {field: str(row[field]) for field in csv_fieldnames}
        for row in expected_csv_rows
    ]
    if actual_rows != normalized_expected_rows:
        raise ValueError(f"{csv_path}: CSV metadata paths, counts, or hashes do not match the plan")


def invalidate_success_metadata(output: str | Path) -> None:
    output_root = Path(output).absolute()
    metadata = _lstat_if_exists(output_root)
    if metadata is None:
        return
    if _metadata_is_link_or_reparse(output_root, metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"{output_root}: unsafe output directory root")
    _remove_regular_metadata(tuple(output_root / name for name in SUCCESS_METADATA_NAMES))


def _directory_file_names(directory: Path) -> set[str]:
    names: set[str] = set()
    for path in directory.iterdir():
        metadata = path.lstat()
        if _metadata_is_link_or_reparse(path, metadata) or not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"{path}: unexpected non-regular output entry")
        names.add(path.name)
    return names


def _validate_exact_output_files(output_root: Path, split: DatasetSplit) -> None:
    for split_name, records in (("train", split.train), ("val", split.val), ("test", split.test)):
        expected_images = {record.image.name for record in records}
        expected_labels = {record.label.name for record in records}
        image_dir = output_root / "images" / split_name
        label_dir = output_root / "labels" / split_name
        actual_images = _directory_file_names(image_dir)
        actual_labels = _directory_file_names(label_dir)
        for kind, expected, actual in (
            ("image", expected_images, actual_images),
            ("label", expected_labels, actual_labels),
        ):
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            if missing or unexpected:
                raise ValueError(
                    f"{split_name}: {kind} file set is not exact; "
                    f"missing={missing}, unexpected={unexpected}"
                )
        image_stems = {Path(name).stem.casefold() for name in actual_images}
        label_stems = {Path(name).stem.casefold() for name in actual_labels}
        if (
            len(image_stems) != len(actual_images)
            or len(label_stems) != len(actual_labels)
            or image_stems != label_stems
        ):
            raise ValueError(f"{split_name}: output image/label pairing is not one-to-one")


def _capture_output_directory_identities(
    output_root: Path,
    directories: Sequence[Path],
) -> dict[Path, tuple[int, int]]:
    identities: dict[Path, tuple[int, int]] = {}
    for directory in (output_root, *directories):
        _validate_output_directory(directory, output_root)
        identities[directory] = _file_identity(directory)
    return identities


def _validate_materialization_state(
    output_root: Path,
    split: DatasetSplit,
    source_snapshots: dict[Path, SourceSnapshot],
    restricted_identities: frozenset[tuple[int, int]],
    directory_identities: dict[Path, tuple[int, int]],
    intended_files: Sequence[tuple[Path, Path]],
) -> None:
    for directory, expected_identity in directory_identities.items():
        _validate_output_directory(directory, output_root)
        if _file_identity(directory) != expected_identity:
            raise ValueError(f"{directory}: output directory identity changed")
    for source, destination in intended_files:
        snapshot = source_snapshots[source.absolute()]
        _validate_source_snapshot(snapshot)
        _validate_independent_destination(
            source,
            destination,
            source_hash=snapshot.sha256,
            restricted_identities=restricted_identities,
        )
    _validate_exact_output_files(output_root, split)


def materialize_dataset(
    split: DatasetSplit,
    classes: Sequence[str],
    output: str | Path,
    seed: int,
    group_span: int,
    split_version: str | None = None,
    canonical_manifest: str | None = None,
) -> dict:
    all_records = (*split.train, *split.val, *split.test)
    _validate_record_identities(all_records)
    _preflight_materialization_paths(split, output)
    source_snapshots, restricted_identities = _restricted_source_snapshots(all_records)
    output_root = _prepare_output_root(output)
    metadata_paths = _preflight_success_metadata(output_root)
    output_directories = tuple(
        output_root / kind / split_name
        for split_name in ("train", "val", "test")
        for kind in ("images", "labels")
    )
    for directory in output_directories:
        _preflight_output_directory(directory, output_root)
    _remove_regular_metadata(metadata_paths)
    for directory in output_directories:
        _ensure_safe_output_directory(directory, output_root)
    output_directory_identities = _capture_output_directory_identities(
        output_root,
        output_directories,
    )
    methods: dict[str, int] = defaultdict(int)
    entries: dict[str, list[dict]] = {}
    csv_rows: list[dict[str, str | int]] = []
    counts: dict[str, int] = {}
    intended_files: list[tuple[Path, Path]] = []
    for split_name, records in (("train", split.train), ("val", split.val), ("test", split.test)):
        image_dir = output_root / "images" / split_name
        label_dir = output_root / "labels" / split_name
        entries[split_name] = []
        counts[split_name] = len(records)
        for record in records:
            image_target = image_dir / record.image.name
            label_target = label_dir / record.label.name
            image_snapshot = source_snapshots[record.image.absolute()]
            label_snapshot = source_snapshots[record.label.absolute()]
            methods[
                _copy_or_verify(
                    record.image,
                    image_target,
                    restricted_identities,
                    image_snapshot,
                )
            ] += 1
            methods[
                _copy_or_verify(
                    record.label,
                    label_target,
                    restricted_identities,
                    label_snapshot,
                )
            ] += 1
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

    _validate_materialization_state(
        output_root,
        split,
        source_snapshots,
        restricted_identities,
        output_directory_identities,
        intended_files,
    )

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
    metadata_contents = {
        "dataset.yaml": yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False),
        "split_manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2),
        "split_manifest.csv": csv_buffer.getvalue(),
    }
    metadata_by_name = {path.name: path for path in metadata_paths}
    metadata_identities: dict[str, tuple[int, int]] = {}
    _ensure_safe_output_directory(output_root, output_root)
    try:
        for name in ("split_manifest.json", "split_manifest.csv"):
            path = metadata_by_name[name]
            metadata_identities[name] = _atomic_write_text(
                path,
                metadata_contents[name],
                newline="" if path.suffix == ".csv" else None,
            )
        _validate_materialization_state(
            output_root,
            split,
            source_snapshots,
            restricted_identities,
            output_directory_identities,
            intended_files,
        )
        dataset_yaml_path = metadata_by_name["dataset.yaml"]
        metadata_identities["dataset.yaml"] = _atomic_write_text(
            dataset_yaml_path,
            metadata_contents["dataset.yaml"],
        )
        _validate_materialization_state(
            output_root,
            split,
            source_snapshots,
            restricted_identities,
            output_directory_identities,
            intended_files,
        )
        _validate_success_metadata(
            metadata_by_name,
            metadata_identities,
            metadata_contents,
            dataset_yaml,
            manifest,
            fieldnames,
            csv_rows,
        )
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
