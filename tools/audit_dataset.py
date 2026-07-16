"""Read-only integrity audit for the restricted YOLO dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, UnidentifiedImageError

from common.errors import AgentError
from data_pipeline.yolo_labels import YoloLabelError, parse_yolo_label


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class AuditIssue:
    code: str
    path: str
    detail: str
    fatal: bool = True


@dataclass(frozen=True)
class ManifestRow:
    image_path: str
    label_path: str
    filename: str
    sensor_type: str
    scene_label: str
    width: int
    height: int
    sha256: str
    has_label: bool
    num_boxes: int


@dataclass
class AuditReport:
    root: str
    image_count: int = 0
    label_count: int = 0
    box_count: int = 0
    class_count: int = 0
    classes: list[str] = field(default_factory=list)
    boxes_per_class: dict[str, int] = field(default_factory=dict)
    sensors: dict[str, int] = field(default_factory=dict)
    scenes: dict[str, int] = field(default_factory=dict)
    image_sizes: dict[str, int] = field(default_factory=dict)
    exact_duplicate_groups: list[list[str]] = field(default_factory=list)
    manifest_rows: list[ManifestRow] = field(default_factory=list)
    issues: list[AuditIssue] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not any(issue.fatal for issue in self.issues)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["valid"] = self.valid
        return payload


def _parse_name(stem: str) -> tuple[str, str]:
    parts = stem.lower().split("_")
    sensor = parts[0] if parts and parts[0] in {"ir", "sar"} else "unknown"
    scene = parts[3] if len(parts) > 3 and parts[3] in {"air", "sea", "urban", "forest"} else "unknown"
    return sensor, scene


def read_classes(root: str | Path) -> list[str]:
    classes_file = Path(root) / "classes.txt"
    if not classes_file.is_file():
        return []
    return [line.strip() for line in classes_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def parse_sensor_scene(stem: str) -> tuple[str, str]:
    return _parse_name(stem)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_yolo_label(label_path: Path, class_count: int | None = None) -> tuple[list[int], list[AuditIssue]]:
    try:
        boxes = parse_yolo_label(label_path, class_count)
    except YoloLabelError as exc:
        if exc.line_number is not None:
            return [], [
                AuditIssue(
                    exc.code,
                    exc.path.name,
                    f"line {exc.line_number}: {exc.detail}",
                )
            ]
        return [], [AuditIssue(exc.code, str(exc.path), exc.detail)]
    if not boxes:
        return [], [AuditIssue("empty_label", label_path.name, "label file has no boxes", fatal=False)]
    return [box.class_id for box in boxes], []


def audit_dataset(root: str | Path) -> AuditReport:
    dataset_root = Path(root).resolve()
    report = AuditReport(root=str(dataset_root))
    if not dataset_root.is_dir():
        report.issues.append(AuditIssue("missing_root", str(dataset_root), "dataset directory does not exist"))
        return report

    classes_file = dataset_root / "classes.txt"
    if not classes_file.is_file():
        report.issues.append(AuditIssue("missing_classes", str(classes_file), "classes.txt is required"))
        return report
    report.classes = read_classes(dataset_root)
    report.class_count = len(report.classes)
    if not report.classes:
        report.issues.append(AuditIssue("empty_classes", str(classes_file), "classes.txt contains no classes"))
        return report

    images = sorted(path for path in dataset_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    labels = sorted(path for path in dataset_root.glob("*.txt") if path.name.lower() != "classes.txt")
    report.image_count = len(images)
    report.label_count = len(labels)
    images_by_stem: dict[str, list[Path]] = defaultdict(list)
    labels_by_stem: dict[str, list[Path]] = defaultdict(list)
    for path in images:
        images_by_stem[path.stem.casefold()].append(path)
    for path in labels:
        labels_by_stem[path.stem.casefold()].append(path)
    for paths in images_by_stem.values():
        if len(paths) > 1:
            report.issues.append(AuditIssue(
                "duplicate_image_stem",
                paths[0].stem,
                f"multiple images share one stem identity: {[path.name for path in paths]}",
            ))
    for paths in labels_by_stem.values():
        if len(paths) > 1:
            report.issues.append(AuditIssue(
                "duplicate_label_stem",
                paths[0].stem,
                f"multiple labels share one stem identity: {[path.name for path in paths]}",
            ))
    for stem_identity in sorted(set(images_by_stem) & set(labels_by_stem)):
        image_paths = images_by_stem[stem_identity]
        label_paths = labels_by_stem[stem_identity]
        if (
            len(image_paths) == 1
            and len(label_paths) == 1
            and image_paths[0].stem != label_paths[0].stem
        ):
            report.issues.append(AuditIssue(
                "case_mismatched_label",
                image_paths[0].name,
                f"image stem {image_paths[0].stem!r} does not exactly match "
                f"label stem {label_paths[0].stem!r}",
            ))
    image_stems = set(images_by_stem)
    label_stems = set(labels_by_stem)
    for stem in sorted(image_stems - label_stems):
        report.issues.append(AuditIssue(
            "missing_label", images_by_stem[stem][0].stem, "image has no same-stem TXT label"
        ))
    for stem in sorted(label_stems - image_stems):
        report.issues.append(AuditIssue(
            "orphan_label", labels_by_stem[stem][0].stem, "label has no same-stem image"
        ))

    sizes: Counter[str] = Counter()
    sensors: Counter[str] = Counter()
    scenes: Counter[str] = Counter()
    hashes: dict[str, list[str]] = defaultdict(list)
    for image_path in images:
        sensor, scene = _parse_name(image_path.stem)
        if sensor == "unknown":
            report.issues.append(
                AuditIssue("unknown_sensor", image_path.name, "filename does not identify IR or SAR")
            )
        if scene == "unknown":
            report.issues.append(
                AuditIssue("unknown_scene", image_path.name, "filename does not identify supported scene")
            )
        sensors[sensor] += 1
        scenes[scene] += 1
        width = 0
        height = 0
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.width, image.height
                sizes[f"{image.width}x{image.height}"] += 1
        except (OSError, UnidentifiedImageError) as exc:
            report.issues.append(AuditIssue("invalid_image", image_path.name, str(exc)))
        digest = _sha256(image_path)
        hashes[digest].append(image_path.name)
        matching_labels = labels_by_stem.get(image_path.stem.casefold(), [])
        label_path = (
            matching_labels[0]
            if len(matching_labels) == 1
            else dataset_root / f"{image_path.stem}.txt"
        )
        class_ids, label_issues = read_yolo_label(label_path, report.class_count) if label_path.is_file() else ([], [])
        report.issues.extend(label_issues)
        report.manifest_rows.append(ManifestRow(
            image_path=str(image_path),
            label_path=str(label_path) if label_path.is_file() else "",
            filename=image_path.name,
            sensor_type=sensor.upper() if sensor in {"ir", "sar"} else "unknown",
            scene_label=scene,
            width=width,
            height=height,
            sha256=digest,
            has_label=label_path.is_file(),
            num_boxes=len(class_ids),
        ))

    box_counts: Counter[int] = Counter()
    for label_path in labels:
        class_ids, _ = read_yolo_label(label_path, report.class_count)
        for class_id in class_ids:
            report.box_count += 1
            box_counts[class_id] += 1

    report.boxes_per_class = {report.classes[index]: box_counts[index] for index in range(report.class_count)}
    report.sensors = dict(sorted(sensors.items()))
    report.scenes = dict(sorted(scenes.items()))
    report.image_sizes = dict(sorted(sizes.items()))
    report.exact_duplicate_groups = [names for names in hashes.values() if len(names) > 1]
    return report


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
        temporary.replace(destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_audit_outputs(report: AuditReport, manifest_path: str | Path, report_path: str | Path) -> None:
    manifest_output = Path(manifest_path)
    report_output = Path(report_path)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_path",
        "label_path",
        "filename",
        "sensor_type",
        "scene_label",
        "width",
        "height",
        "sha256",
        "has_label",
        "num_boxes",
    ]
    manifest_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(manifest_buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in report.manifest_rows:
        writer.writerow(asdict(row))

    issue_counts = Counter(issue.code for issue in report.issues)
    lines = [
        "# Dataset Label Check Report",
        "",
        f"Root: `{report.root}`",
        f"Valid: {report.valid}",
        f"Image count: {report.image_count}",
        f"Label count: {report.label_count}",
        f"Box count: {report.box_count}",
        f"Class count: {report.class_count}",
        "",
        "## Classes",
        "",
    ]
    lines.extend(f"- {index}: {name}" for index, name in enumerate(report.classes))
    lines.extend(["", "## Sensors", ""])
    lines.extend(f"- {sensor}: {count}" for sensor, count in sorted(report.sensors.items()))
    lines.extend(["", "## Scenes", ""])
    lines.extend(f"- {scene}: {count}" for scene, count in sorted(report.scenes.items()))
    lines.extend(["", "## Image Sizes", ""])
    lines.extend(f"- {size}: {count}" for size, count in sorted(report.image_sizes.items()))
    lines.extend(["", "## Issues", ""])
    if issue_counts:
        lines.extend(f"- {code}: {count}" for code, count in sorted(issue_counts.items()))
        lines.extend(["", "## Issue Details", ""])
        lines.extend(f"- [{issue.code}] `{issue.path}`: {issue.detail}" for issue in report.issues[:200])
        if len(report.issues) > 200:
            lines.append(f"- ... {len(report.issues) - 200} more issues omitted")
    else:
        lines.append("- none")
    lines.append("")
    _atomic_write_text(manifest_output, manifest_buffer.getvalue(), newline="")
    _atomic_write_text(report_output, "\n".join(lines))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a same-directory YOLO dataset without modifying it")
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts") / "data_manifest.csv")
    parser.add_argument("--report", type=Path, default=Path("docs") / "label_check_report.md")
    args = parser.parse_args(argv)
    try:
        report = audit_dataset(args.root)
        write_audit_outputs(report, args.manifest, args.report)
        summary = report.to_dict()
        summary.pop("manifest_rows", None)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if report.valid else 2
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
