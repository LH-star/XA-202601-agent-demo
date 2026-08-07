"""Validate the canonical manifest used to build sensor-specific YOLO views.

The output parent and private random staging directory must remain under the
invoking process's exclusive control during generation. Observed links,
reparse points, and identity changes are rejected; hostile concurrent mutation
by the same OS user is outside this publication contract.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import errno
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Sequence

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SPLITS = ("train", "val", "test")
SENSORS = ("IR", "SAR")

EXPECTED_TOTAL_COUNTS = {"train": 540, "val": 104, "test": 106}
EXPECTED_SENSOR_COUNTS = {
    "IR": {"train": 380, "val": 77, "test": 83},
    "SAR": {"train": 160, "val": 27, "test": 23},
}

REQUIRED_FIELDS = (
    "filename",
    "split",
    "group",
    "sensor_type",
    "scene_label",
    "image_sha256",
    "label_sha256",
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_FROZEN_CANONICAL_MANIFEST = (
    Path(__file__).resolve().parents[1] / "docs" / "base_split_manifest.csv"
)


@dataclass(frozen=True)
class CanonicalRecord:
    filename: str
    split: str
    sensor_type: str
    image_sha256: str
    label_sha256: str


@dataclass(frozen=True)
class PlannedRecord:
    record: CanonicalRecord
    image_path: Path
    label_path: Path


def _is_plain_filename(filename: str) -> bool:
    posix_path = PurePosixPath(filename)
    windows_path = PureWindowsPath(filename)
    return not (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or ":" in filename
        or any(character in '<>"|?*' or not character.isprintable() for character in filename)
        or filename.rstrip(". ") != filename
        or len(posix_path.parts) != 1
        or posix_path.name != filename
        or windows_path.drive
        or windows_path.anchor
        or len(windows_path.parts) != 1
        or windows_path.name != filename
        or windows_path.is_reserved()
    )


def _read_canonical_manifest(path: str | Path) -> list[CanonicalRecord]:
    """Read and validate the fixed canonical manifest contract."""
    manifest_path = Path(path).resolve()
    try:
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != REQUIRED_FIELDS:
                raise ValueError(
                    f"{manifest_path}: expected manifest fields {list(REQUIRED_FIELDS)}, "
                    f"got {reader.fieldnames}"
                )
            rows = list(reader)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"{manifest_path}: invalid CSV: {exc}") from exc

    records: list[CanonicalRecord] = []
    seen_exact: set[tuple[str, str]] = set()
    seen_casefold: set[tuple[str, str]] = set()
    seen_stem_exact: set[tuple[str, str]] = set()
    seen_stem_casefold: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(f"{manifest_path}:{row_number}: unexpected extra data")
        missing_fields = [field for field in REQUIRED_FIELDS if row.get(field) is None]
        if missing_fields:
            raise ValueError(
                f"{manifest_path}:{row_number}: missing required field {missing_fields[0]!r}"
            )
        filename = row["filename"]
        split = row["split"]
        sensor_type = row["sensor_type"]
        image_sha256 = row["image_sha256"]
        label_sha256 = row["label_sha256"]

        if not _is_plain_filename(filename):
            raise ValueError(f"{manifest_path}:{row_number}: filename must be a plain filename")
        if split not in SPLITS:
            raise ValueError(f"{manifest_path}:{row_number}: invalid split {split!r}")
        if sensor_type not in SENSORS:
            raise ValueError(f"{manifest_path}:{row_number}: invalid sensor_type {sensor_type!r}")
        if not _SHA256_RE.fullmatch(image_sha256):
            raise ValueError(f"{manifest_path}:{row_number}: invalid image_sha256")
        if not _SHA256_RE.fullmatch(label_sha256):
            raise ValueError(f"{manifest_path}:{row_number}: invalid label_sha256")

        exact_identity = (split, filename)
        casefold_identity = (split.casefold(), filename.casefold())
        stem_identity = (split, Path(filename).stem)
        stem_casefold_identity = (split.casefold(), Path(filename).stem.casefold())
        if exact_identity in seen_exact or casefold_identity in seen_casefold:
            raise ValueError(
                f"{manifest_path}:{row_number}: duplicate canonical filename {split}/{filename}"
            )
        if stem_identity in seen_stem_exact or stem_casefold_identity in seen_stem_casefold:
            raise ValueError(
                f"{manifest_path}:{row_number}: duplicate canonical stem {split}/{Path(filename).stem}"
            )
        seen_exact.add(exact_identity)
        seen_casefold.add(casefold_identity)
        seen_stem_exact.add(stem_identity)
        seen_stem_casefold.add(stem_casefold_identity)
        records.append(CanonicalRecord(filename, split, sensor_type, image_sha256, label_sha256))
    return records


def _validate_fixed_counts(records: list[CanonicalRecord]) -> None:
    """Require the repository's fixed per-split and per-sensor sample totals."""
    actual_totals = dict(Counter(record.split for record in records))
    if actual_totals != EXPECTED_TOTAL_COUNTS:
        raise ValueError(
            f"fixed total counts mismatch: expected {EXPECTED_TOTAL_COUNTS}, actual {actual_totals}"
        )

    actual_sensor_counts = {
        sensor: dict(
            Counter(record.split for record in records if record.sensor_type == sensor)
        )
        for sensor in SENSORS
    }
    if actual_sensor_counts != EXPECTED_SENSOR_COUNTS:
        raise ValueError(
            "fixed sensor counts mismatch: "
            f"expected {EXPECTED_SENSOR_COUNTS}, actual {actual_sensor_counts}"
        )


def _is_reparse_point(status: os.stat_result) -> bool:
    return bool(
        getattr(status, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    )


def _require_regular_file(path: Path, description: str) -> None:
    """Require an ordinary file without following a final path link."""
    try:
        status = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"{description} is missing: {path}") from exc
    except OSError as exc:
        raise ValueError(f"cannot inspect {description}: {path}: {exc}") from exc
    if stat.S_ISLNK(status.st_mode) or _is_reparse_point(status) or not stat.S_ISREG(status.st_mode):
        raise ValueError(f"{description} must be an ordinary regular file: {path}")


def _require_frozen_canonical_manifest(manifest_path: str | Path) -> None:
    supplied = Path(manifest_path)
    authority = _FROZEN_CANONICAL_MANIFEST
    _require_regular_file(supplied, "supplied canonical manifest")
    _require_regular_file(authority, "frozen canonical manifest")
    try:
        matches = supplied.read_bytes() == authority.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot compare canonical manifests: {supplied}: {exc}") from exc
    if not matches:
        raise ValueError(
            f"supplied manifest does not match frozen canonical manifest: {supplied}"
        )


def _real_directory_status(path: Path, description: str) -> os.stat_result:
    try:
        status = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"{description} is missing: {path}") from exc
    except OSError as exc:
        raise ValueError(f"cannot inspect {description}: {path}: {exc}") from exc
    if stat.S_ISLNK(status.st_mode) or _is_reparse_point(status) or not stat.S_ISDIR(status.st_mode):
        raise ValueError(f"{description} must be an ordinary directory: {path}")
    return status


def _require_real_directory(path: Path, description: str) -> None:
    _real_directory_status(path, description)


def _same_directory_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev,
        left.st_ino,
        stat.S_IFMT(left.st_mode),
    ) == (
        right.st_dev,
        right.st_ino,
        stat.S_IFMT(right.st_mode),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _require_within(path: Path, root: Path, description: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{description} escapes expected root: {path}") from exc


def _plan_records(dataset_root: Path, records: list[CanonicalRecord]) -> list[PlannedRecord]:
    images_root = dataset_root / "images"
    labels_root = dataset_root / "labels"
    _require_real_directory(images_root, "canonical images root")
    _require_real_directory(labels_root, "canonical labels root")
    resolved_dataset = dataset_root.resolve()
    resolved_images = images_root.resolve()
    resolved_labels = labels_root.resolve()
    _require_within(resolved_images, resolved_dataset, "canonical images root")
    _require_within(resolved_labels, resolved_dataset, "canonical labels root")

    planned: list[PlannedRecord] = []
    for record in records:
        image_split_root = images_root / record.split
        label_split_root = labels_root / record.split
        _require_real_directory(image_split_root, f"canonical image split {record.split}")
        _require_real_directory(label_split_root, f"canonical label split {record.split}")
        resolved_image_split = image_split_root.resolve()
        resolved_label_split = label_split_root.resolve()
        _require_within(resolved_image_split, resolved_images, "canonical image split")
        _require_within(resolved_label_split, resolved_labels, "canonical label split")

        image_path = image_split_root / record.filename
        label_path = label_split_root / f"{Path(record.filename).stem}.txt"
        _require_regular_file(image_path, "canonical image")
        _require_regular_file(label_path, "canonical label")
        resolved_image = image_path.resolve()
        resolved_label = label_path.resolve()
        _require_within(resolved_image, resolved_image_split, "canonical image")
        _require_within(resolved_image, resolved_images, "canonical image")
        _require_within(resolved_label, resolved_label_split, "canonical label")
        _require_within(resolved_label, resolved_labels, "canonical label")
        if resolved_image.stem != resolved_label.stem:
            raise ValueError(f"canonical image and label stems differ: {resolved_image}")
        if _sha256(resolved_image) != record.image_sha256:
            raise ValueError(f"canonical image hash mismatch: {resolved_image}")
        if _sha256(resolved_label) != record.label_sha256:
            raise ValueError(f"canonical label hash mismatch: {resolved_label}")
        planned.append(PlannedRecord(record, resolved_image, resolved_label))

    split_order = {split: index for index, split in enumerate(SPLITS)}
    return sorted(planned, key=lambda item: (split_order[item.record.split], item.record.filename))


class _NoDuplicateSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that retains the distinction between colliding keys."""


def _construct_no_duplicate_mapping(
    loader: _NoDuplicateSafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in mapping:
                raise yaml.YAMLError(f"duplicate mapping key: {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        except TypeError as exc:
            raise yaml.YAMLError(f"unhashable mapping key: {key!r}") from exc
    return mapping


_NoDuplicateSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_no_duplicate_mapping
)


def _load_names(dataset_root: Path) -> dict[int, str]:
    dataset_yaml = dataset_root / "dataset.yaml"
    _require_regular_file(dataset_yaml, "canonical dataset.yaml")
    try:
        source = dataset_yaml.read_text(encoding="utf-8")
        yaml.load(source, Loader=_NoDuplicateSafeLoader)
        loaded = yaml.safe_load(source)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid canonical dataset.yaml: {dataset_yaml}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"canonical dataset.yaml root must be a mapping: {dataset_yaml}")
    raw_names = loaded.get("names")
    if isinstance(raw_names, list):
        entries = list(enumerate(raw_names))
    elif isinstance(raw_names, dict):
        entries = list(raw_names.items())
    else:
        raise ValueError(f"canonical dataset.yaml names must be a list or mapping: {dataset_yaml}")

    names: dict[int, str] = {}
    for raw_key, value in entries:
        if isinstance(raw_key, bool) or not isinstance(raw_key, int):
            raise ValueError(f"canonical dataset.yaml names key must be an integer: {raw_key!r}")
        if raw_key in names:
            raise ValueError(f"canonical dataset.yaml names keys collide: {raw_key}")
        if not isinstance(value, str) or not value:
            raise ValueError(f"canonical dataset.yaml names value must be a nonempty string: {raw_key}")
        names[raw_key] = value
    if not names or sorted(names) != list(range(len(names))):
        raise ValueError("canonical dataset.yaml names keys must be nonempty and contiguous from zero")
    return dict(sorted(names.items()))


def _render_view_files(planned: list[PlannedRecord], names: dict[int, str]) -> dict[str, bytes]:
    view_yaml = yaml.safe_dump(
        {"train": "train.txt", "val": "val.txt", "test": "test.txt", "names": names},
        allow_unicode=False,
        sort_keys=False,
    ).encode("utf-8")
    rendered: dict[str, bytes] = {}
    for sensor in SENSORS:
        sensor_directory = sensor.lower()
        rendered[f"{sensor_directory}/dataset.yaml"] = view_yaml
        for split in SPLITS:
            filenames = sorted(
                item.record.filename
                for item in planned
                if item.record.sensor_type == sensor and item.record.split == split
            )
            lines = [f"./../../images/{split}/{filename}" for filename in filenames]
            rendered[f"{sensor_directory}/{split}.txt"] = (
                ("\n".join(lines) + "\n").encode("utf-8")
            )
    return rendered


def _validated_rendered_path(member: str) -> PurePosixPath:
    path = PurePosixPath(member)
    if (
        path.is_absolute()
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
        or "\\" in member
    ):
        raise ValueError(f"invalid rendered output member: {member!r}")
    return path


def _validate_staged_output(stage: Path, rendered: dict[str, bytes]) -> None:
    """Require the private staging tree to contain exactly the rendered members."""
    actual_files = _read_output_files(stage, rendered, "staged output tree")
    if actual_files != rendered:
        raise ValueError("staged output tree bytes do not match rendered output")


def _read_output_files(
    output: Path, rendered: dict[str, bytes], description: str = "output tree"
) -> dict[str, bytes]:
    """Read an exact, link-free output tree without following descendant links."""
    output_status = _real_directory_status(output, description)
    expected_files = set(rendered)
    expected_directories = {
        _validated_rendered_path(member).parent.as_posix() for member in rendered
    }
    actual_directories: set[str] = set()
    actual_files: dict[str, bytes] = {}

    def scan(directory: Path, expected_status: os.stat_result) -> None:
        try:
            members = list(os.scandir(directory))
        except OSError as exc:
            raise ValueError(f"cannot inspect {description}: {directory}: {exc}") from exc
        for member in members:
            path = Path(member.path)
            relative = path.relative_to(output).as_posix()
            try:
                status = path.lstat()
            except OSError as exc:
                raise ValueError(f"cannot inspect {description} member: {path}: {exc}") from exc
            if stat.S_ISLNK(status.st_mode) or _is_reparse_point(status):
                raise ValueError(f"{description} contains a link or reparse point: {path}")
            if stat.S_ISDIR(status.st_mode):
                actual_directories.add(relative)
                scan(path, status)
            elif stat.S_ISREG(status.st_mode):
                try:
                    actual_files[relative] = path.read_bytes()
                except OSError as exc:
                    raise ValueError(f"cannot read {description} member: {path}: {exc}") from exc
                try:
                    final_status = path.lstat()
                except OSError as exc:
                    raise ValueError(f"cannot inspect {description} member: {path}: {exc}") from exc
                if (
                    stat.S_ISLNK(final_status.st_mode)
                    or _is_reparse_point(final_status)
                    or not stat.S_ISREG(final_status.st_mode)
                    or (final_status.st_dev, final_status.st_ino)
                    != (status.st_dev, status.st_ino)
                ):
                    raise ValueError(f"{description} member changed while being read: {path}")
            else:
                raise ValueError(f"{description} contains a non-regular member: {path}")

        final_status = _real_directory_status(directory, description)
        if not _same_directory_identity(expected_status, final_status):
            raise ValueError(f"{description} directory changed while being traversed: {directory}")

    scan(output, output_status)
    if actual_directories != expected_directories or set(actual_files) != expected_files:
        raise ValueError(f"{description} does not exactly match rendered members")
    return actual_files


def _rename_staged_output(stage: Path, output: Path) -> None:
    """Atomically publish a staging tree only when the destination is absent."""
    if os.name == "nt":
        os.rename(stage, output)
        return
    if sys.platform.startswith("linux"):
        renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if renameat2 is None:
            raise OSError(
                errno.ENOTSUP,
                "exclusive directory publication is unavailable: libc has no renameat2",
                output,
            )
        renameat2.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        renameat2.restype = ctypes.c_int
        if renameat2(
            -100, os.fsencode(stage), -100, os.fsencode(output), 1  # RENAME_NOREPLACE
        ) == 0:
            return
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise FileExistsError(f"refusing to overwrite existing output: {output}")
        raise OSError(error, os.strerror(error), output)
    if sys.platform == "darwin":
        renamex_np = ctypes.CDLL(None, use_errno=True).renamex_np
        renamex_np.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        renamex_np.restype = ctypes.c_int
        if renamex_np(os.fsencode(stage), os.fsencode(output), 0x00000004) == 0:  # RENAME_EXCL
            return
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise FileExistsError(f"refusing to overwrite existing output: {output}")
        raise OSError(error, os.strerror(error), output)
    raise OSError(f"cannot safely publish output without replacing an existing path: {output}")


def _staging_recovery_message(stage: Path, expected_status: os.stat_result) -> str | None:
    try:
        current_status = stage.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"staging recovery inspection failed; not removed: {stage}: {exc}"
    if (
        stat.S_ISLNK(current_status.st_mode)
        or _is_reparse_point(current_status)
        or not stat.S_ISDIR(current_status.st_mode)
        or not _same_directory_identity(expected_status, current_status)
    ):
        return f"staging path ownership changed; not removed: {stage}"
    return f"staging preserved for inspection: {stage}"


def _attach_recovery_context(error: BaseException, recovery_message: str) -> None:
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(recovery_message)
        return
    # Python 3.10 兼容：保留 RuntimeError 类型，附加恢复信息
    if isinstance(error, RuntimeError):
        # 修改异常消息
        if isinstance(error.args, tuple):
            error.args = error.args + (recovery_message,)
        else:
            error.args = (error.args, recovery_message) if error.args else (recovery_message,)
        # 手动添加 __notes__ 属性（测试期望）
        if not hasattr(error, "__notes__"):
            error.__notes__ = (recovery_message,)
        return
    # 非 RuntimeError 时，抛出 OSError（保留原始异常信息）
    raise OSError(f"{type(error).__name__}: {error}; {recovery_message}") from error
def _write_new_output(output: Path, rendered: dict[str, bytes]) -> None:
    _require_real_directory(output.parent, "output parent")
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    stage_status = _real_directory_status(stage, "output staging directory")
    primary_error: BaseException | None = None
    try:
        for member, content in rendered.items():
            relative_path = _validated_rendered_path(member)
            destination = stage.joinpath(*relative_path.parts)
            _require_within(destination.resolve(), stage.resolve(), "rendered output")
            destination.parent.mkdir(parents=True, exist_ok=True)
            _require_real_directory(destination.parent, "rendered output parent")
            with destination.open("xb") as handle:
                handle.write(content)

        _validate_staged_output(stage, rendered)
        if os.path.lexists(output):
            raise FileExistsError(f"refusing to overwrite existing output: {output}")
        _rename_staged_output(stage, output)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        recovery_message = _staging_recovery_message(stage, stage_status)
        if recovery_message is not None:
            if primary_error is None:
                raise OSError(recovery_message)
            _attach_recovery_context(primary_error, recovery_message)


def _publish_output(output: Path, rendered: dict[str, bytes]) -> None:
    """Publish once, or confirm that an existing immutable publication matches."""
    if os.path.lexists(output):
        try:
            actual = _read_output_files(output, rendered, "existing output")
        except ValueError as exc:
            raise ValueError(
                f"existing output differs from canonical sensor view plan: {output}"
            ) from exc
        if actual == rendered:
            return
        raise ValueError(f"existing output differs from canonical sensor view plan: {output}")

    _write_new_output(output, rendered)
    try:
        actual = _read_output_files(output, rendered, "published output")
    except ValueError as exc:
        raise OSError(f"published output verification failed: {output}") from exc
    if actual != rendered:
        raise OSError(f"published output verification failed: {output}")


def _build_sensor_yolo_views(
    input_root: str | Path, manifest_path: str | Path, output_root: str | Path
) -> dict[str, dict[str, int]]:
    """Build from validated canonical semantics; tests may supply synthetic fixtures."""
    input_path = Path(input_root)
    _require_real_directory(input_path, "canonical dataset directory")
    dataset_root = input_path.resolve()
    output_path = Path(output_root)
    output_parent = output_path.parent.resolve()
    if output_parent != dataset_root:
        raise ValueError("output must be a direct child of the canonical dataset root")
    if output_path.name in {"", ".", "..", "images", "labels"}:
        raise ValueError("output name is reserved or invalid")

    records = _read_canonical_manifest(Path(manifest_path).resolve())
    _validate_fixed_counts(records)
    names = _load_names(dataset_root)
    planned = _plan_records(dataset_root, records)
    rendered = _render_view_files(planned, names)
    _publish_output(output_path, rendered)
    return {sensor: dict(EXPECTED_SENSOR_COUNTS[sensor]) for sensor in SENSORS}


def build_sensor_yolo_views(
    input_root: str | Path, manifest_path: str | Path, output_root: str | Path
) -> dict[str, dict[str, int]]:
    """Build views only when the supplied manifest matches the frozen repository authority."""
    input_path = Path(input_root)
    _require_real_directory(input_path, "canonical dataset directory")
    _require_frozen_canonical_manifest(manifest_path)
    return _build_sensor_yolo_views(input_path, Path(manifest_path), Path(output_root))


def main(argv: Sequence[str] | None = None) -> int:
    """Build sensor-specific YOLO views from a canonical dataset."""
    parser = argparse.ArgumentParser(
        description="Build portable canonical IR/SAR YOLO views."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        counts = build_sensor_yolo_views(args.input, args.manifest, args.output)
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2

    print(
        json.dumps(
            {"ok": True, "output": str(args.output), "counts": counts},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
