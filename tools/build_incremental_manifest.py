"""Build an incremental-learning manifest from an existing YOLO split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.errors import AgentError
from data_pipeline.manifest_paths import path_relative_to_manifest, resolve_manifest_path
from data_pipeline.yolo_labels import parse_yolo_label
from tools.audit_dataset import IMAGE_SUFFIXES, parse_sensor_scene


def _read_split_rows(dataset_root: Path) -> list[dict[str, str]]:
    csv_path = dataset_root / "split_manifest.csv"
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["image_path"] = str(resolve_manifest_path(row.get("image_path", ""), csv_path))
            row["label_path"] = str(resolve_manifest_path(row.get("label_path", ""), csv_path))
        return rows

    json_path = dataset_root / "split_manifest.json"
    if json_path.is_file():
        manifest = json.loads(json_path.read_text(encoding="utf-8"))
        rows: list[dict[str, str]] = []
        for split, entries in manifest.get("splits", {}).items():
            for entry in entries:
                stem = entry.get("stem", "")
                rows.append({
                    "image_path": str(resolve_manifest_path(entry.get("image_path", ""), json_path))
                    if entry.get("image_path") else str(dataset_root / "images" / split / f"{stem}.png"),
                    "label_path": str(resolve_manifest_path(entry.get("label_path", ""), json_path))
                    if entry.get("label_path") else str(dataset_root / "labels" / split / f"{stem}.txt"),
                    "filename": f"{stem}.png",
                    "split": split,
                    "sensor_type": (entry.get("sensor") or "").upper(),
                    "scene_label": entry.get("scene", ""),
                })
        return rows

    rows = []
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        if not image_dir.is_dir():
            continue
        for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
            rows.append({
                "image_path": str(image_path),
                "label_path": str(dataset_root / "labels" / split / f"{image_path.stem}.txt"),
                "filename": image_path.name,
                "split": split,
                "sensor_type": "",
                "scene_label": "",
            })
    return rows


def build_incremental_manifest(input_root: str | Path, output_path: str | Path) -> list[dict[str, str]]:
    dataset_root = Path(input_root).resolve()
    output = Path(output_path).resolve()
    rows = []
    for split_row in _read_split_rows(dataset_root):
        image_path = Path(split_row.get("image_path", ""))
        label_path = Path(split_row.get("label_path", ""))
        sensor, scene = parse_sensor_scene(image_path.stem or Path(split_row.get("filename", "")).stem)
        boxes = parse_yolo_label(label_path)
        class_ids = {box.class_id for box in boxes}
        rows.append({
            "image_path": path_relative_to_manifest(image_path, output),
            "label_path": path_relative_to_manifest(label_path, output),
            "split": split_row.get("split", ""),
            "stage": f"base_{split_row.get('split', '')}",
            "class_ids": "|".join(str(class_id) for class_id in sorted(class_ids)),
            "sensor_type": split_row.get("sensor_type") or sensor.upper(),
            "scene_label": split_row.get("scene_label") or scene,
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", "label_path", "split", "stage", "class_ids", "sensor_type", "scene_label"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an incremental learning manifest from a YOLO dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs") / "incremental_split_manifest.csv")
    args = parser.parse_args(argv)
    try:
        rows = build_incremental_manifest(args.input, args.output)
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "rows": len(rows), "output": str(args.output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
