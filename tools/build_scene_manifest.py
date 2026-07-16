"""Build a scene-classification manifest from a YOLO dataset tree."""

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
from tools.audit_dataset import IMAGE_SUFFIXES, parse_sensor_scene


def _rows_from_split_csv(dataset_root: Path) -> list[dict[str, str]]:
    manifest_path = dataset_root / "split_manifest.csv"
    if not manifest_path.is_file():
        return []
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    output: list[dict[str, str]] = []
    for row in rows:
        image_value = row.get("image_path", "")
        image_path = resolve_manifest_path(image_value, manifest_path) if image_value else (
            dataset_root / "images" / row.get("split", "") / row.get("filename", "")
        )
        filename = image_path.stem
        sensor, scene = parse_sensor_scene(filename)
        output.append({
            "image_path": str(image_path),
            "split": row.get("split", ""),
            "scene_label": row.get("scene_label") or scene,
            "sensor_type": row.get("sensor_type") or sensor.upper(),
        })
    return output


def _rows_from_split_json(dataset_root: Path) -> list[dict[str, str]]:
    manifest_path = dataset_root / "split_manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output: list[dict[str, str]] = []
    for split, entries in manifest.get("splits", {}).items():
        for entry in entries:
            image_value = entry.get("image_path", "")
            image_path = resolve_manifest_path(image_value, manifest_path) if image_value else (
                dataset_root / "images" / split / f"{entry.get('stem', '')}.png"
            )
            stem = entry.get("stem") or image_path.stem
            sensor, scene = parse_sensor_scene(stem)
            output.append({
                "image_path": str(image_path),
                "split": split,
                "scene_label": entry.get("scene") or scene,
                "sensor_type": (entry.get("sensor") or sensor).upper(),
            })
    return output


def _rows_from_tree(dataset_root: Path) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        if not image_dir.is_dir():
            continue
        for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
            sensor, scene = parse_sensor_scene(image_path.stem)
            output.append({
                "image_path": str(image_path),
                "split": split,
                "scene_label": scene,
                "sensor_type": sensor.upper(),
            })
    return output


def build_scene_manifest(input_root: str | Path, output_path: str | Path, process_version: str) -> list[dict[str, str]]:
    dataset_root = Path(input_root).resolve()
    rows = _rows_from_split_csv(dataset_root) or _rows_from_split_json(dataset_root) or _rows_from_tree(dataset_root)
    output = Path(output_path).resolve()
    for row in rows:
        row["image_path"] = path_relative_to_manifest(row["image_path"], output)
        row["process_version"] = process_version

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", "split", "scene_label", "sensor_type", "process_version"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a scene recognition manifest from a YOLO dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--process-version", required=True)
    args = parser.parse_args(argv)
    try:
        rows = build_scene_manifest(args.input, args.output, args.process_version)
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "rows": len(rows), "output": str(args.output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
