"""Create candidate processed YOLO datasets without changing labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from PIL import Image

from common.errors import AgentError, ConfigError
from data_pipeline.image_processing import (
    PROCESS_MODES,
    get_process_parameters,
    processing_backend,
    process_image as _process_image,
    sensor_from_filename,
)
from data_pipeline.manifest_paths import resolve_manifest_path


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
_SENSOR_UNSET = object()
ParentIdentity = tuple[int, int]
MemberIdentity = tuple[int, int, int, int]
ImageDimensions = tuple[int, int]


@dataclass(frozen=True)
class PlannedMember:
    path: Path
    identity: MemberIdentity
    sha256: str
    dimensions: ImageDimensions | None


@dataclass(frozen=True)
class PlannedSample:
    image: PlannedMember
    label: PlannedMember


SamplePlan = dict[str, dict[str, PlannedSample]]


def process_image(
    image: Image.Image,
    mode: str,
    brightness_factor: float | None = None,
    *,
    sensor: str | object = _SENSOR_UNSET,
) -> Image.Image:
    """Delegate processing while preserving the tool's legacy IR-like calls."""
    effective_sensor = "IR" if sensor is _SENSOR_UNSET else sensor
    return _process_image(
        image,
        mode,
        sensor=effective_sensor,
        brightness_factor=brightness_factor,
    )


def _effective_mode_for_sensor(sensor: str, mode: str, ir_mode: str | None, sar_mode: str | None) -> str:
    if sensor == "IR" and ir_mode is not None:
        return ir_mode
    if sensor == "SAR" and sar_mode is not None:
        return sar_mode
    return mode


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _decoded_image(path: Path, split: str, role: str) -> Iterator[Image.Image]:
    image: Image.Image | None = None
    try:
        image = Image.open(path)
        image.load()
    except Exception as exc:
        if image is not None:
            image.close()
        raise ValueError(f"{role} image is invalid: {split}/{path.name}") from exc
    try:
        yield image
    finally:
        image.close()


def _lstat_if_exists(path: Path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _is_link_or_reparse(metadata) -> bool:
    if stat.S_ISLNK(metadata.st_mode):
        return True
    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _metadata_identity(metadata) -> ParentIdentity:
    return (metadata.st_dev, metadata.st_ino)


def _member_identity(metadata) -> MemberIdentity:
    return (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns)


def _regular_source_member_metadata(path: Path, description: str):
    metadata = _lstat_if_exists(path)
    if metadata is None:
        raise ValueError(f"{description} disappeared: {path}")
    if _is_link_or_reparse(metadata):
        raise ValueError(f"{description} must not be a link or reparse point: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{description} must be a regular file: {path}")
    return metadata


def _snapshot_source_member(
    path: Path,
    description: str,
    *,
    image_split: str | None = None,
) -> PlannedMember:
    before = _regular_source_member_metadata(path, description)
    identity = _member_identity(before)
    digest = _sha256(path)
    dimensions = None
    if image_split is not None:
        with _decoded_image(path, image_split, "source") as image:
            dimensions = image.size
    after = _regular_source_member_metadata(path, description)
    if _member_identity(after) != identity:
        raise ValueError(f"{description} identity changed during preflight: {path}")
    return PlannedMember(path=path, identity=identity, sha256=digest, dimensions=dimensions)


def _assert_planned_member(member: PlannedMember, description: str) -> None:
    before = _regular_source_member_metadata(member.path, description)
    if _member_identity(before) != member.identity:
        raise ValueError(f"{description} identity changed after preflight: {member.path}")
    digest = _sha256(member.path)
    after = _regular_source_member_metadata(member.path, description)
    if _member_identity(after) != member.identity:
        raise ValueError(f"{description} identity changed while reading: {member.path}")
    if digest != member.sha256:
        raise ValueError(f"{description} content changed after preflight: {member.path}")


def _real_directory_identity(path: Path, description: str) -> ParentIdentity:
    metadata = _lstat_if_exists(path)
    if metadata is None:
        raise ValueError(f"{description} does not exist: {path}")
    if _is_link_or_reparse(metadata):
        raise ValueError(f"{description} must not be a link or reparse point: {path}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"{description} must be a directory: {path}")
    return _metadata_identity(metadata)


def _revalidate_parent_identity(path: Path, expected: ParentIdentity) -> None:
    actual = _real_directory_identity(path, "output parent")
    if actual != expected:
        raise ValueError(f"output parent identity changed during generation: {path}")


def _plan_source_dataset(src: Path) -> SamplePlan:
    roots = {kind: src / kind for kind in ("images", "labels")}
    for kind, root in roots.items():
        _real_directory_identity(root, f"source {kind} root")

    planned: SamplePlan = {}
    for split in SPLITS:
        image_dir = roots["images"] / split
        label_dir = roots["labels"] / split
        image_directory_metadata = _lstat_if_exists(image_dir)
        label_directory_metadata = _lstat_if_exists(label_dir)
        if image_directory_metadata is not None:
            _real_directory_identity(image_dir, f"source images/{split} directory")
        if label_directory_metadata is not None:
            _real_directory_identity(label_dir, f"source labels/{split} directory")
        images: dict[str, PlannedMember] = {}
        labels: dict[str, PlannedMember] = {}
        image_members = image_dir.iterdir() if image_directory_metadata is not None else ()
        for path in image_members:
            _regular_source_member_metadata(path, "source image member")
            if path.suffix.lower() not in IMG_EXTS:
                continue
            if path.stem in images:
                raise ValueError(f"source image stem collision in split {split}: {path.stem}")
            images[path.stem] = _snapshot_source_member(
                path,
                "source image member",
                image_split=split,
            )
        label_members = label_dir.iterdir() if label_directory_metadata is not None else ()
        for path in label_members:
            _regular_source_member_metadata(path, "source label member")
            if path.suffix.lower() != ".txt":
                continue
            if path.stem in labels:
                raise ValueError(f"source label stem collision in split {split}: {path.stem}")
            labels[path.stem] = _snapshot_source_member(path, "source label member")
        if images.keys() != labels.keys():
            raise ValueError(f"source image/label stems differ for split {split}")
        planned[split] = {
            stem: PlannedSample(image=images[stem], label=labels[stem])
            for stem in sorted(images)
        }
    return planned


def _validate_empty_real_directory(path: Path, expected_identity: ParentIdentity | None = None) -> None:
    metadata = _lstat_if_exists(path)
    if metadata is None:
        raise ValueError(f"output destination disappeared before promotion: {path}")
    if _is_link_or_reparse(metadata):
        raise ValueError(f"output destination must not be a link or reparse point: {path}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"output destination must be a directory: {path}")
    if expected_identity is not None and _metadata_identity(metadata) != expected_identity:
        raise ValueError(f"output destination identity changed during generation: {path}")
    if any(path.iterdir()):
        raise ValueError(f"existing output directory must be empty: {path}")


def _preflight_paths(
    input_root: str | Path,
    output_root: str | Path,
) -> tuple[Path, Path, bool, ParentIdentity | None, ParentIdentity | None, SamplePlan]:
    source_candidate = Path(input_root)
    if not source_candidate.is_absolute():
        source_candidate = Path.cwd() / source_candidate
    source_metadata = _lstat_if_exists(source_candidate)
    if source_metadata is None:
        raise FileNotFoundError(f"input dataset not found: {source_candidate}")
    if _is_link_or_reparse(source_metadata):
        raise ValueError(f"input dataset must not be a link or reparse point: {source_candidate}")
    if not stat.S_ISDIR(source_metadata.st_mode):
        raise ValueError(f"input dataset must be a directory: {source_candidate}")
    source_identity = _metadata_identity(source_metadata)
    src = source_candidate.resolve(strict=True)
    resolved_source_metadata = _lstat_if_exists(src)
    if resolved_source_metadata is None:
        raise ValueError(f"input dataset disappeared during preflight: {source_candidate}")
    if _is_link_or_reparse(resolved_source_metadata):
        raise ValueError(f"input dataset must not be a link or reparse point: {source_candidate}")
    if not stat.S_ISDIR(resolved_source_metadata.st_mode):
        raise ValueError(f"input dataset must be a directory: {source_candidate}")
    if _metadata_identity(resolved_source_metadata) != source_identity:
        raise ValueError(f"input dataset identity changed during preflight: {source_candidate}")
    planned_samples = _plan_source_dataset(src)

    output_candidate = Path(output_root)
    if not output_candidate.is_absolute():
        output_candidate = Path.cwd() / output_candidate
    resolved_parent = output_candidate.parent.resolve()
    dst = resolved_parent / output_candidate.name
    parent_metadata = _lstat_if_exists(resolved_parent)
    if parent_metadata is None:
        parent_identity = None
    else:
        parent_identity = _real_directory_identity(resolved_parent, "output parent")

    if src == dst or src.is_relative_to(dst) or dst.is_relative_to(src):
        raise ValueError(f"input and output paths overlap: input={src}, output={dst}")

    first_metadata = _lstat_if_exists(dst)
    second_metadata = _lstat_if_exists(dst)
    if first_metadata is None or second_metadata is None:
        if first_metadata is not None or second_metadata is not None:
            raise ValueError(f"output destination changed during preflight: {dst}")
        return src, dst, False, parent_identity, None, planned_samples
    if _is_link_or_reparse(first_metadata) or _is_link_or_reparse(second_metadata):
        raise ValueError(f"output destination must not be a link or reparse point: {dst}")
    if not stat.S_ISDIR(first_metadata.st_mode) or not stat.S_ISDIR(second_metadata.st_mode):
        raise ValueError(f"output destination must be a directory: {dst}")
    destination_identity = _metadata_identity(first_metadata)
    if _metadata_identity(second_metadata) != destination_identity:
        raise ValueError(f"output destination identity changed during preflight: {dst}")
    if any(dst.iterdir()):
        raise ValueError(f"existing output directory must be empty: {dst}")
    return src, dst, True, parent_identity, destination_identity, planned_samples


def _copy_and_rebase_manifest_csv(src: Path, dst: Path, planned_samples: SamplePlan) -> None:
    source_csv = src / "split_manifest.csv"
    target_csv = dst / "split_manifest.csv"
    if source_csv.is_file():
        with source_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fieldnames_list = list(reader.fieldnames or [])
        missing_hash_fields = {
            field for field in ("image_sha256", "label_sha256") if field not in fieldnames_list
        }
    else:
        fieldnames_list = [
            "image_path",
            "label_path",
            "filename",
            "split",
            "sensor_type",
            "image_sha256",
            "label_sha256",
        ]
        rows = []
        for split in SPLITS:
            for sample in planned_samples[split].values():
                rows.append({
                    "image_path": "",
                    "label_path": "",
                    "filename": sample.image.path.name,
                    "split": split,
                    "sensor_type": sensor_from_filename(sample.image.path),
                    "image_sha256": sample.image.sha256,
                    "label_sha256": sample.label.sha256,
                })
        missing_hash_fields = set()

    if not fieldnames_list:
        fieldnames_list = ["image_path", "label_path", "filename", "split"]
    for required_field in (
        "image_path",
        "label_path",
        "filename",
        "split",
        "image_sha256",
        "label_sha256",
    ):
        if required_field not in fieldnames_list:
            fieldnames_list.append(required_field)
    for row in rows:
        split = row.get("split", "")
        filename = row.get("filename") or Path(row.get("image_path", "")).name
        label_name = Path(row.get("label_path", "")).name or f"{Path(filename).stem}.txt"
        row["filename"] = filename
        row["image_path"] = PurePosixPath("images", split, filename).as_posix()
        row["label_path"] = PurePosixPath("labels", split, label_name).as_posix()
        sample = planned_samples.get(split, {}).get(Path(filename).stem)
        if sample is None:
            raise ValueError(f"CSV manifest references unexpected sample: {split}/{Path(filename).stem}")
        if "image_sha256" in missing_hash_fields:
            row["image_sha256"] = sample.image.sha256
        if "label_sha256" in missing_hash_fields:
            row["label_sha256"] = sample.label.sha256
    with target_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames_list)
        writer.writeheader()
        writer.writerows(rows)


def _copy_and_rebase_manifest_json(src: Path, dst: Path, planned_samples: SamplePlan) -> None:
    source_json = src / "split_manifest.json"
    target_json = dst / "split_manifest.json"
    if source_json.is_file():
        manifest = json.loads(source_json.read_text(encoding="utf-8"))
    else:
        splits: dict[str, list[dict[str, object]]] = {}
        counts: dict[str, int] = {}
        for split_name in SPLITS:
            entries = []
            for sample in planned_samples[split_name].values():
                entries.append({
                    "stem": sample.image.path.stem,
                    "sensor": sensor_from_filename(sample.image.path),
                    "split": split_name,
                    "image_path": sample.image.path.name,
                    "label_path": sample.label.path.name,
                    "image_sha256": sample.image.sha256,
                    "label_sha256": sample.label.sha256,
                })
            splits[split_name] = entries
            counts[split_name] = len(entries)
        manifest = {"counts": counts, "splits": splits}

    for split_name, entries in manifest.get("splits", {}).items():
        for entry in entries:
            stem = entry.get("stem")
            image_name = Path(entry.get("image_path") or f"{stem}.png").name
            label_name = Path(entry.get("label_path") or f"{stem}.txt").name
            entry["image_path"] = PurePosixPath("images", split_name, image_name).as_posix()
            entry["label_path"] = PurePosixPath("labels", split_name, label_name).as_posix()
            sample = planned_samples.get(split_name, {}).get(Path(image_name).stem)
            if sample is None:
                raise ValueError(
                    f"JSON manifest references unexpected sample: {split_name}/{Path(image_name).stem}"
                )
            if "image_sha256" not in entry:
                entry["image_sha256"] = sample.image.sha256
            if "label_sha256" not in entry:
                entry["label_sha256"] = sample.label.sha256
    target_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _copy_metadata(src: Path, dst: Path, planned_samples: SamplePlan) -> None:
    _copy_and_rebase_manifest_json(src, dst, planned_samples)
    _copy_and_rebase_manifest_csv(src, dst, planned_samples)

    dataset_yaml_path = src / "dataset.yaml"
    if dataset_yaml_path.is_file():
        dataset_yaml = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8")) or {}
    else:
        dataset_yaml = {}
    dataset_yaml["path"] = "."
    dataset_yaml["train"] = "images/train"
    dataset_yaml["val"] = "images/val"
    dataset_yaml["test"] = "images/test"
    (dst / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _build_processed_dataset(
    src: Path,
    stage: Path,
    planned_samples: SamplePlan,
    mode: str = "raw",
    brightness_factor: float | None = None,
    ir_mode: str | None = None,
    sar_mode: str | None = None,
) -> dict[str, object]:
    if _lstat_if_exists(stage) is not None:
        raise ValueError(f"staging dataset must not already exist: {stage}")
    stage.mkdir()

    counts: dict[str, int] = {}
    mode_counts: dict[str, int] = {}
    sensor_counts: dict[str, int] = {}
    for split in SPLITS:
        out_dir = stage / "images" / split
        label_dir = stage / "labels" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for sample in planned_samples[split].values():
            image_path = sample.image.path
            label_path = sample.label.path
            sensor = sensor_from_filename(image_path)
            effective_mode = _effective_mode_for_sensor(sensor, mode, ir_mode, sar_mode)
            target_path = out_dir / image_path.name
            _assert_planned_member(sample.image, "source image member")
            if effective_mode == "raw":
                shutil.copy2(image_path, target_path)
                _assert_planned_member(sample.image, "source image member")
                if _sha256(target_path) != sample.image.sha256:
                    raise ValueError(f"raw image bytes changed during copy: {split}/{image_path.name}")
            else:
                with _decoded_image(image_path, split, "source") as image:
                    processed = process_image(
                        image,
                        effective_mode,
                        sensor=sensor,
                        brightness_factor=brightness_factor,
                    )
                    processed.save(target_path)
                _assert_planned_member(sample.image, "source image member")
            target_label = label_dir / label_path.name
            _assert_planned_member(sample.label, "source label member")
            shutil.copy2(label_path, target_label)
            _assert_planned_member(sample.label, "source label member")
            if _sha256(target_label) != sample.label.sha256:
                raise ValueError(f"label bytes changed during copy: {split}/{label_path.name}")
            mode_counts[effective_mode] = mode_counts.get(effective_mode, 0) + 1
            sensor_counts[sensor] = sensor_counts.get(sensor, 0) + 1
            count += 1
        counts[split] = count

    _copy_metadata(src, stage, planned_samples)
    effective_modes = {
        "IR": ir_mode if ir_mode is not None else mode,
        "SAR": sar_mode if sar_mode is not None else mode,
    }
    report = [
        "# Augmentation Report",
        "",
        f"Input dataset: `{src}`",
        "Output dataset: `.`",
        f"Mode: `{mode}`",
        f"IR mode: `{effective_modes['IR']}`",
        f"SAR mode: `{effective_modes['SAR']}`",
        f"Brightness factor override: {brightness_factor}",
        "",
        "Labels were copied without modification. No IR/SAR paired or synchronized augmentation was applied.",
        "",
        "## Parameters",
        "",
    ]
    for sensor, process_mode in effective_modes.items():
        report.append(f"### {sensor} / {process_mode}")
        report.append(f"- backend: {processing_backend(process_mode)}")
        parameters = get_process_parameters(process_mode, sensor, brightness_factor)
        for key, value in parameters.items():
            report.append(f"- {key}: {value}")
        report.append("")
    report.extend([
        "## Counts",
        "",
    ])
    report.extend(f"- {split}: {count}" for split, count in counts.items())
    report.extend(["", "## Sensor Counts", ""])
    report.extend(f"- {sensor}: {count}" for sensor, count in sorted(sensor_counts.items()))
    report.extend(["", "## Mode Counts", ""])
    report.extend(f"- {process_mode}: {count}" for process_mode, count in sorted(mode_counts.items()))
    report.append("")
    (stage / "augmentation_report.md").write_text("\n".join(report), encoding="utf-8")
    return {
        "mode": mode,
        "ir_mode": ir_mode,
        "sar_mode": sar_mode,
        "effective_modes": effective_modes,
        "input": str(src),
        "output": ".",
        "counts": counts,
        "mode_counts": mode_counts,
    }


def _validate_manifest_reference(value: object, manifest_path: Path, stage: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"manifest path must be a nonempty string in {manifest_path}")
    path = Path(value)
    portable_path = PurePosixPath(value)
    if path.is_absolute() or portable_path.is_absolute():
        raise ValueError(f"manifest path must be relative: {value}")
    if "\\" in value:
        raise ValueError(f"manifest path must use POSIX separators: {value}")
    resolved = resolve_manifest_path(value, manifest_path)
    if not resolved.is_relative_to(stage.resolve()):
        raise ValueError(f"manifest path escapes processed dataset: {value}")
    if not resolved.is_file():
        raise ValueError(f"manifest path does not exist: {value}")
    return resolved


def _validate_portable_split_path(value: object, kind: str, split: str, manifest_path: Path, stage: Path) -> Path:
    resolved = _validate_manifest_reference(value, manifest_path, stage)
    parts = PurePosixPath(value).parts
    if len(parts) != 3 or parts[0] != kind or parts[1] != split:
        raise ValueError(f"manifest path must have the form {kind}/{split}/<name>: {value}")
    return resolved


def _validate_manifest_hash(
    record: Mapping[str, object],
    field: str,
    planned_member: PlannedMember,
    context: str,
) -> str:
    value = record.get(field)
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"{context} requires a nonempty 64-hex {field}: {planned_member.path.name}")
    if value != planned_member.sha256:
        raise ValueError(f"{context} has stale {field}: {planned_member.path.name}")
    return value


def _validate_processed_dataset(
    source: Path,
    stage: Path,
    expected_counts: Mapping[str, int],
    mode: str = "raw",
    ir_mode: str | None = None,
    sar_mode: str | None = None,
    planned_samples: SamplePlan | None = None,
) -> None:
    if planned_samples is None:
        planned_samples = _plan_source_dataset(source)
    planned_counts = {split: len(planned_samples[split]) for split in SPLITS}
    if dict(expected_counts) != planned_counts:
        raise ValueError(f"expected processed counts do not match source plan: {dict(expected_counts)}")

    required_files = (
        stage / "dataset.yaml",
        stage / "augmentation_report.md",
        stage / "split_manifest.csv",
        stage / "split_manifest.json",
    )
    for required_file in required_files:
        if not required_file.is_file():
            raise ValueError(f"processed dataset is missing required file: {required_file.name}")

    actual_references: dict[tuple[str, str], tuple[str, str]] = {}
    for split in SPLITS:
        stage_images = sorted(
            path for path in (stage / "images" / split).iterdir() if path.suffix.lower() in IMG_EXTS
        )
        stage_labels = sorted((stage / "labels" / split).glob("*.txt"))
        image_by_stem: dict[str, Path] = {}
        label_by_stem: dict[str, Path] = {}
        for image_path in stage_images:
            metadata = _lstat_if_exists(image_path)
            if metadata is None or _is_link_or_reparse(metadata) or not stat.S_ISREG(metadata.st_mode):
                raise ValueError(f"processed image must be a regular file: {image_path}")
            if image_path.stem in image_by_stem:
                raise ValueError(f"processed image stem collision for split {split}: {image_path.stem}")
            image_by_stem[image_path.stem] = image_path
        for label_path in stage_labels:
            metadata = _lstat_if_exists(label_path)
            if metadata is None or _is_link_or_reparse(metadata) or not stat.S_ISREG(metadata.st_mode):
                raise ValueError(f"processed label must be a regular file: {label_path}")
            if label_path.stem in label_by_stem:
                raise ValueError(f"processed label stem collision for split {split}: {label_path.stem}")
            label_by_stem[label_path.stem] = label_path
        if image_by_stem.keys() != label_by_stem.keys():
            raise ValueError(f"processed image/label stems differ for split {split}")
        if image_by_stem.keys() != planned_samples[split].keys():
            raise ValueError(f"processed samples differ from source plan for split {split}")
        expected_count = planned_counts[split]
        if len(stage_images) != expected_count or len(stage_labels) != expected_count:
            raise ValueError(
                f"processed split {split} count mismatch: expected {expected_count}, "
                f"found {len(stage_images)} images and {len(stage_labels)} labels"
            )

        for stem, sample in planned_samples[split].items():
            source_image = sample.image.path
            source_label = sample.label.path
            stage_image = image_by_stem[stem]
            label_path = label_by_stem[stem]
            if label_path.name != source_label.name:
                raise ValueError(f"processed label filename changed: {label_path.name}")
            _assert_planned_member(sample.label, "source label member")
            if _sha256(label_path) != sample.label.sha256:
                raise ValueError(f"processed label bytes changed: {label_path.name}")
            if stage_image.name != source_image.name:
                raise ValueError(f"processed image filename changed: {stage_image.name}")
            sensor = sensor_from_filename(source_image)
            effective_mode = _effective_mode_for_sensor(sensor, mode, ir_mode, sar_mode)
            _assert_planned_member(sample.image, "source image member")
            source_size = sample.image.dimensions
            if source_size is None:
                raise ValueError(f"source image dimensions are missing from preflight plan: {split}/{source_image.name}")
            with _decoded_image(stage_image, split, "processed") as stage_handle:
                processed_size = stage_handle.size
            if processed_size != source_size:
                raise ValueError(
                    f"processed image dimensions changed: {split}/{source_image.name} "
                    f"from {source_size} to {processed_size}"
                )
            if effective_mode == "raw":
                if _sha256(stage_image) != sample.image.sha256:
                    raise ValueError(f"raw image bytes changed: {split}/{source_image.name}")
            actual_references[(split, stem)] = (
                stage_image.relative_to(stage).as_posix(),
                label_path.relative_to(stage).as_posix(),
            )

    csv_path = stage / "split_manifest.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        csv_fieldnames = set(reader.fieldnames or [])
    missing_csv_hash_fields = {"image_sha256", "label_sha256"} - csv_fieldnames
    if missing_csv_hash_fields:
        raise ValueError(
            f"CSV manifest is missing required hash fields: {sorted(missing_csv_hash_fields)}"
        )
    csv_references: dict[tuple[str, str], tuple[str, str]] = {}
    csv_hashes: dict[tuple[str, str], tuple[str, str]] = {}
    for row in rows:
        split = row.get("split", "")
        if split not in SPLITS:
            raise ValueError(f"CSV manifest has unknown split: {split}")
        image_path = _validate_portable_split_path(row.get("image_path"), "images", split, csv_path, stage)
        label_path = _validate_portable_split_path(row.get("label_path"), "labels", split, csv_path, stage)
        if image_path.stem != label_path.stem:
            raise ValueError(f"CSV manifest image/label stems differ: {image_path.name}")
        stem = image_path.stem
        key = (split, stem)
        if key in csv_references:
            raise ValueError(f"CSV manifest has duplicate sample: {split}/{stem}")
        if row.get("filename") != image_path.name:
            raise ValueError(f"CSV manifest filename is inconsistent: {row.get('filename')}")
        if "stem" in row and row.get("stem") != stem:
            raise ValueError(f"CSV manifest stem is inconsistent: {row.get('stem')}")
        if key not in actual_references:
            raise ValueError(f"CSV manifest references unexpected sample: {split}/{stem}")
        sample = planned_samples[split][stem]
        csv_hashes[key] = (
            _validate_manifest_hash(row, "image_sha256", sample.image, "CSV manifest"),
            _validate_manifest_hash(row, "label_sha256", sample.label, "CSV manifest"),
        )
        csv_references[key] = (
            image_path.relative_to(stage).as_posix(),
            label_path.relative_to(stage).as_posix(),
        )
    if csv_references != actual_references:
        raise ValueError("CSV manifest samples do not exactly match processed dataset")

    json_path = stage / "split_manifest.json"
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("JSON manifest must contain a splits object")
    if set(splits) != set(SPLITS):
        raise ValueError("JSON manifest must contain exactly train, val, and test splits")
    if manifest.get("counts") != planned_counts:
        raise ValueError("JSON manifest counts do not match processed dataset")
    json_references: dict[tuple[str, str], tuple[str, str]] = {}
    json_hashes: dict[tuple[str, str], tuple[str, str]] = {}
    for split, entries in splits.items():
        if split not in SPLITS or not isinstance(entries, list):
            raise ValueError(f"JSON manifest has invalid split: {split}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"JSON manifest entry must be an object in split {split}")
            image_path = _validate_portable_split_path(entry.get("image_path"), "images", split, json_path, stage)
            label_path = _validate_portable_split_path(entry.get("label_path"), "labels", split, json_path, stage)
            if image_path.stem != label_path.stem:
                raise ValueError(f"JSON manifest image/label stems differ: {image_path.name}")
            stem = image_path.stem
            key = (split, stem)
            if key in json_references:
                raise ValueError(f"JSON manifest has duplicate sample: {split}/{stem}")
            if entry.get("stem") != stem or entry.get("split") != split:
                raise ValueError(f"JSON manifest stem/split is inconsistent: {split}/{stem}")
            if "filename" in entry and entry.get("filename") != image_path.name:
                raise ValueError(f"JSON manifest filename is inconsistent: {entry.get('filename')}")
            if key not in actual_references:
                raise ValueError(f"JSON manifest references unexpected sample: {split}/{stem}")
            sample = planned_samples[split][stem]
            json_hashes[key] = (
                _validate_manifest_hash(entry, "image_sha256", sample.image, "JSON manifest"),
                _validate_manifest_hash(entry, "label_sha256", sample.label, "JSON manifest"),
            )
            json_references[key] = (
                image_path.relative_to(stage).as_posix(),
                label_path.relative_to(stage).as_posix(),
            )
    if json_references != actual_references:
        raise ValueError("JSON manifest samples do not exactly match processed dataset")
    if json_references != csv_references:
        raise ValueError("CSV and JSON manifest paths disagree")
    if json_hashes != csv_hashes:
        raise ValueError("CSV and JSON manifest hashes disagree")

    dataset_yaml = yaml.safe_load((stage / "dataset.yaml").read_text(encoding="utf-8")) or {}
    expected_yaml_paths = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
    }
    for key, expected in expected_yaml_paths.items():
        if dataset_yaml.get(key) != expected:
            raise ValueError(f"dataset.yaml {key} must be portable: expected {expected!r}")


def _replace_path(source: Path, destination: Path) -> Path:
    return source.replace(destination)


def _promote_processed_dataset(
    stage: Path,
    dst: Path,
    temporary_root: Path,
    destination_existed: bool,
    parent_identity: ParentIdentity,
    destination_identity: ParentIdentity | None,
) -> None:
    backup = temporary_root / "original-destination"
    if destination_existed:
        _revalidate_parent_identity(dst.parent, parent_identity)
        _validate_empty_real_directory(dst, destination_identity)
        _replace_path(dst, backup)
    else:
        _revalidate_parent_identity(dst.parent, parent_identity)
        if _lstat_if_exists(dst) is not None:
            raise ValueError(f"output destination appeared during generation: {dst}")

    try:
        _revalidate_parent_identity(dst.parent, parent_identity)
        if _lstat_if_exists(dst) is not None:
            raise ValueError(f"output destination appeared before promotion: {dst}")
        _replace_path(stage, dst)
    except BaseException:
        if destination_existed:
            _revalidate_parent_identity(dst.parent, parent_identity)
            _validate_empty_real_directory(backup, destination_identity)
            if _lstat_if_exists(dst) is not None:
                raise RuntimeError(f"cannot restore original output because destination is occupied: {dst}")
            _replace_path(backup, dst)
        raise


def make_processed_dataset(
    input_root: str | Path,
    output_root: str | Path,
    mode: str = "raw",
    brightness_factor: float | None = None,
    ir_mode: str | None = None,
    sar_mode: str | None = None,
) -> dict[str, object]:
    if mode not in PROCESS_MODES:
        raise ConfigError(f"mode must be one of {sorted(PROCESS_MODES)}")
    if ir_mode is not None and ir_mode not in PROCESS_MODES:
        raise ConfigError(f"ir_mode must be one of {sorted(PROCESS_MODES)}")
    if sar_mode is not None and sar_mode not in PROCESS_MODES:
        raise ConfigError(f"sar_mode must be one of {sorted(PROCESS_MODES)}")

    src, dst, destination_existed, parent_identity, destination_identity, planned_samples = _preflight_paths(
        input_root,
        output_root,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    if parent_identity is None:
        parent_identity = _real_directory_identity(dst.parent, "output parent")
    else:
        _revalidate_parent_identity(dst.parent, parent_identity)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=f".{dst.name}.") as temporary_root_value:
        temporary_root = Path(temporary_root_value)
        stage = temporary_root / "dataset"
        summary = _build_processed_dataset(src, stage, planned_samples, mode, brightness_factor, ir_mode, sar_mode)
        _validate_processed_dataset(src, stage, summary["counts"], mode, ir_mode, sar_mode, planned_samples)
        _promote_processed_dataset(
            stage,
            dst,
            temporary_root,
            destination_existed,
            parent_identity,
            destination_identity,
        )

    summary["output"] = str(dst)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a candidate processed YOLO dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", default="raw", choices=sorted(PROCESS_MODES))
    parser.add_argument("--ir-mode", choices=sorted(PROCESS_MODES), default=None)
    parser.add_argument("--sar-mode", choices=sorted(PROCESS_MODES), default=None)
    parser.add_argument("--brightness-factor", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        summary = make_processed_dataset(
            args.input,
            args.output,
            args.mode,
            args.brightness_factor,
            args.ir_mode,
            args.sar_mode,
        )
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
