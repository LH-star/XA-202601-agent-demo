"""Prepare the official R2 incremental Round 1 training release locally.

The source directory is always treated as read-only.  This module creates
independent IR and SAR artifact views whose labels retain only the new classes
while their manifests retain source class provenance for auditing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Mapping

from data_pipeline.yolo_labels import parse_yolo_label
from incremental.data_config import load_canonical_class_names, load_class_names_file
from tools.audit_dataset import audit_dataset, parse_sensor_scene, write_audit_outputs


ROUND_1_STAGE = "incremental_round_1"
OLD_CLASS_IDS = frozenset({0, 1, 2, 3})
NEW_CLASS_IDS = frozenset({4, 5})
DECLARED_CLASS_IDS = OLD_CLASS_IDS | NEW_CLASS_IDS
DEFAULT_EXPECTED_COUNTS: dict[str, int] = {"total": 140, "IR": 100, "SAR": 40}
_MANIFEST_FIELDS = (
    "image_path",
    "label_path",
    "split",
    "stage",
    "class_ids",
    "sensor_type",
    "scene_label",
)


class OfficialRoundError(ValueError):
    """Raised when the local source cannot be accepted as official Round 1."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _validate_output_path(source_root: Path, output_root: Path) -> None:
    if _is_within(output_root, source_root) or _is_within(source_root, output_root):
        raise OfficialRoundError("output directory must not overlap official source data")
    if output_root.exists() and not output_root.is_dir():
        raise OfficialRoundError(f"output path is not a directory: {output_root}")
    if output_root.is_dir() and any(output_root.iterdir()):
        raise OfficialRoundError(f"output directory must not already contain data: {output_root}")


def load_round_one_class_names(source_root: str | Path) -> dict[int, str]:
    """Read official classes.txt and guarantee the base class IDs did not move."""
    root = Path(source_root).resolve()
    official = load_class_names_file(root / "classes.txt")
    canonical = load_canonical_class_names()
    if set(official) != set(range(6)):
        raise OfficialRoundError("official classes.txt must define contiguous class IDs 0..5")
    for class_id, class_name in canonical.items():
        if official[class_id] != class_name:
            raise OfficialRoundError(
                "official classes.txt must preserve canonical base classes: "
                f"ID {class_id} expected {class_name!r}, got {official[class_id]!r}"
            )
    if len(set(official.values())) != len(official):
        raise OfficialRoundError("official classes.txt contains duplicate class names")
    return official


def _filter_to_new_labels(source_label: Path, destination_label: Path) -> tuple[int, ...]:
    """Validate one source YOLO label and write its new-class-only copy."""
    boxes = parse_yolo_label(source_label)
    source_class_ids = tuple(sorted({box.class_id for box in boxes}))
    unknown = sorted(set(source_class_ids) - DECLARED_CLASS_IDS)
    if unknown:
        raise OfficialRoundError(
            f"label contains classes outside official Round 1 IDs 0..5: {source_label}: {unknown}"
        )
    if not (set(source_class_ids) & NEW_CLASS_IDS):
        raise OfficialRoundError(f"label has no declared new-class annotation: {source_label}")

    filtered: list[str] = []
    for raw_line in source_label.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        class_id = int(stripped.split(maxsplit=1)[0])
        if class_id in NEW_CLASS_IDS:
            filtered.append(raw_line)
    if not filtered:
        raise OfficialRoundError(f"label has no declared new-class annotation: {source_label}")

    destination_label.parent.mkdir(parents=True, exist_ok=True)
    destination_label.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    return source_class_ids


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _verify_expected_counts(counts: Mapping[str, int], expected: Mapping[str, int]) -> None:
    actual = {"total": sum(counts.values()), **dict(counts)}
    required = {"total", "IR", "SAR"}
    if set(expected) != required:
        raise OfficialRoundError(f"expected_counts must contain exactly {sorted(required)}")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in expected.values()):
        raise OfficialRoundError("expected_counts values must be non-negative integers")
    if actual != dict(expected):
        raise OfficialRoundError(f"unexpected official Round 1 sensor counts: got {actual}, expected {dict(expected)}")


def _report_lines(summary: Mapping[str, object]) -> str:
    sensor_counts = summary["by_sensor"]
    return "\n".join(
        (
            "# Official Incremental Round 1 Preparation",
            "",
            f"- stage: `{ROUND_1_STAGE}`",
            f"- total_images: {summary['total_images']}",
            f"- IR: {sensor_counts['IR']}",
            f"- SAR: {sensor_counts['SAR']}",
            f"- issue_count: {summary['issue_count']}",
            "- source data was read only; copied labels retain only new class IDs 4 and 5.",
            "",
        )
    )


def prepare_official_incremental_round(
    source: str | Path,
    output: str | Path,
    *,
    expected_counts: Mapping[str, int] = DEFAULT_EXPECTED_COUNTS,
) -> dict[str, object]:
    """Materialise auditable IR/SAR views for official ``incremental_round_1``.

    ``source`` is never modified. ``output`` must not exist or must be empty;
    it is only published after audit, copy, manifest and SHA256 verification.
    """
    source_root = Path(source).resolve()
    output_root = Path(output).resolve()
    if not source_root.is_dir():
        raise OfficialRoundError(f"official source directory does not exist: {source_root}")
    _validate_output_path(source_root, output_root)
    class_names = load_round_one_class_names(source_root)

    audit = audit_dataset(source_root)
    if not audit.valid:
        details = "; ".join(f"{issue.code}:{issue.path}" for issue in audit.issues)
        raise OfficialRoundError(f"official source audit failed: {details}")

    rows_by_sensor: dict[str, list[dict[str, str]]] = {"IR": [], "SAR": []}
    for record in audit.manifest_rows:
        image_path = Path(record.image_path)
        label_path = Path(record.label_path)
        sensor_raw, scene = parse_sensor_scene(image_path.stem)
        sensor = sensor_raw.upper()
        if sensor not in rows_by_sensor or scene not in {"air", "sea", "urban", "forest"}:
            raise OfficialRoundError(f"unrecognised sensor or scene in {image_path.name}")
        if not label_path.is_file():
            raise OfficialRoundError(f"missing label for official image: {image_path}")
        rows_by_sensor[sensor].append({
            "image_path": str(image_path),
            "label_path": str(label_path),
            "scene_label": record.scene_label,
            "filename": image_path.name,
        })
    for rows in rows_by_sensor.values():
        rows.sort(key=lambda row: row["filename"])
    _verify_expected_counts(
        {sensor: len(rows) for sensor, rows in rows_by_sensor.items()},
        expected_counts,
    )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.staging.", dir=output_root.parent))
    try:
        audit_dir = staging_root / "audit"
        write_audit_outputs(audit, audit_dir / "data_manifest.csv", audit_dir / "label_check_report.md")
        shutil.copy2(source_root / "classes.txt", staging_root / "classes.txt")
        if _sha256(source_root / "classes.txt") != _sha256(staging_root / "classes.txt"):
            raise OfficialRoundError("classes.txt SHA256 verification failed")

        global_rows: list[dict[str, str]] = []
        snapshot_rows: list[dict[str, object]] = []
        sensor_manifest_paths: dict[str, str] = {}
        for sensor, source_rows in rows_by_sensor.items():
            sensor_dir = staging_root / "views" / sensor.lower()
            images_dir = sensor_dir / "images" / "incremental"
            labels_dir = sensor_dir / "labels" / "incremental"
            sensor_rows: list[dict[str, str]] = []
            for source_row in source_rows:
                source_image = Path(source_row["image_path"])
                source_label = Path(source_row["label_path"])
                copied_image = images_dir / source_image.name
                copied_label = labels_dir / source_label.name
                images_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_image, copied_image)
                class_ids = _filter_to_new_labels(source_label, copied_label)
                if _sha256(source_image) != _sha256(copied_image):
                    raise OfficialRoundError(f"image SHA256 verification failed: {source_image}")
                relative_image = (Path("images") / "incremental" / copied_image.name).as_posix()
                relative_label = (Path("labels") / "incremental" / copied_label.name).as_posix()
                sensor_row = {
                    "image_path": relative_image,
                    "label_path": relative_label,
                    "split": "incremental",
                    "stage": ROUND_1_STAGE,
                    "class_ids": "|".join(str(class_id) for class_id in class_ids),
                    "sensor_type": sensor,
                    "scene_label": source_row["scene_label"],
                }
                sensor_rows.append(sensor_row)
                global_rows.append({
                    **sensor_row,
                    "image_path": (Path("views") / sensor.lower() / relative_image).as_posix(),
                    "label_path": (Path("views") / sensor.lower() / relative_label).as_posix(),
                })
                snapshot_rows.append({
                    "filename": source_image.name,
                    "sensor_type": sensor,
                    "source_image_sha256": _sha256(source_image),
                    "source_label_sha256": _sha256(source_label),
                    "copied_image_sha256": _sha256(copied_image),
                    "filtered_label_sha256": _sha256(copied_label),
                })
            sensor_manifest = sensor_dir / "incremental_manifest.csv"
            _write_manifest(sensor_manifest, sensor_rows)
            sensor_manifest_paths[sensor] = str((output_root / sensor_manifest.relative_to(staging_root)).resolve())

        global_rows.sort(key=lambda row: row["image_path"])
        _write_manifest(staging_root / "incremental_manifest.csv", global_rows)
        summary: dict[str, object] = {
            "stage": ROUND_1_STAGE,
            "output": str(output_root),
            "total_images": len(global_rows),
            "by_sensor": {sensor: len(rows) for sensor, rows in rows_by_sensor.items()},
            "issue_count": len(audit.issues),
            "classes": class_names,
            "manifest": str(output_root / "incremental_manifest.csv"),
            "sensor_manifests": sensor_manifest_paths,
        }
        (staging_root / "source_snapshot.json").write_text(
            json.dumps(
                {
                    "source_root": str(source_root),
                    "classes_sha256": _sha256(source_root / "classes.txt"),
                    "files": snapshot_rows,
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        (staging_root / "prepared_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        (staging_root / "prepared_report.md").write_text(_report_lines(summary), encoding="utf-8")

        if output_root.exists():
            output_root.rmdir()
        os.replace(staging_root, output_root)
        return summary
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
