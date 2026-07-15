"""Create candidate processed YOLO datasets without changing labels."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Sequence

import yaml
from PIL import Image

from common.errors import ConfigError
from data_pipeline.image_processing import (
    PROCESS_MODES,
    get_process_parameters,
    processing_backend,
    process_image as _process_image,
    sensor_from_filename,
)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_SENSOR_UNSET = object()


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


def _copy_and_rebase_manifest_csv(src: Path, dst: Path) -> None:
    source_csv = src / "split_manifest.csv"
    target_csv = dst / "split_manifest.csv"
    if not source_csv.is_file():
        return
    with source_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = handle.readline()
    if not rows:
        shutil.copy2(source_csv, target_csv)
        return

    fieldnames_list = list(rows[0].keys())
    for row in rows:
        split = row.get("split", "")
        filename = row.get("filename") or Path(row.get("image_path", "")).name
        label_name = Path(row.get("label_path", "")).name or f"{Path(filename).stem}.txt"
        row["image_path"] = str(dst / "images" / split / filename)
        row["label_path"] = str(dst / "labels" / split / label_name)
    with target_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames_list)
        writer.writeheader()
        writer.writerows(rows)


def _copy_and_rebase_manifest_json(src: Path, dst: Path) -> None:
    source_json = src / "split_manifest.json"
    target_json = dst / "split_manifest.json"
    if not source_json.is_file():
        return
    manifest = json.loads(source_json.read_text(encoding="utf-8"))
    for split_name, entries in manifest.get("splits", {}).items():
        for entry in entries:
            stem = entry.get("stem")
            image_name = Path(entry.get("image_path", f"{stem}.png")).name
            label_name = Path(entry.get("label_path", f"{stem}.txt")).name
            entry["image_path"] = str(dst / "images" / split_name / image_name)
            entry["label_path"] = str(dst / "labels" / split_name / label_name)
    target_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _copy_metadata(src: Path, dst: Path) -> None:
    shutil.copytree(src / "labels", dst / "labels", dirs_exist_ok=True)
    _copy_and_rebase_manifest_json(src, dst)
    _copy_and_rebase_manifest_csv(src, dst)

    dataset_yaml_path = src / "dataset.yaml"
    if dataset_yaml_path.is_file():
        dataset_yaml = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8")) or {}
    else:
        dataset_yaml = {}
    dataset_yaml["path"] = str(dst.resolve())
    dataset_yaml.setdefault("train", "images/train")
    dataset_yaml.setdefault("val", "images/val")
    dataset_yaml.setdefault("test", "images/test")
    (dst / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")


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
    src = Path(input_root).resolve()
    dst = Path(output_root).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"input dataset not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    mode_counts: dict[str, int] = {}
    sensor_counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        in_dir = src / "images" / split
        out_dir = dst / "images" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        if in_dir.is_dir():
            for image_path in sorted(path for path in in_dir.iterdir() if path.suffix.lower() in IMG_EXTS):
                sensor = sensor_from_filename(image_path)
                effective_mode = _effective_mode_for_sensor(sensor, mode, ir_mode, sar_mode)
                target_path = out_dir / image_path.name
                if effective_mode == "raw":
                    shutil.copy2(image_path, target_path)
                else:
                    with Image.open(image_path) as image:
                        processed = _process_image(
                            image,
                            effective_mode,
                            sensor=sensor,
                            brightness_factor=brightness_factor,
                        )
                        processed.save(target_path)
                mode_counts[effective_mode] = mode_counts.get(effective_mode, 0) + 1
                sensor_counts[sensor] = sensor_counts.get(sensor, 0) + 1
                count += 1
        counts[split] = count

    _copy_metadata(src, dst)
    effective_modes = {
        "IR": ir_mode if ir_mode is not None else mode,
        "SAR": sar_mode if sar_mode is not None else mode,
    }
    report = [
        "# Augmentation Report",
        "",
        f"Input dataset: `{src}`",
        f"Output dataset: `{dst}`",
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
    (dst / "augmentation_report.md").write_text("\n".join(report), encoding="utf-8")
    return {
        "mode": mode,
        "ir_mode": ir_mode,
        "sar_mode": sar_mode,
        "effective_modes": effective_modes,
        "input": str(src),
        "output": str(dst),
        "counts": counts,
        "mode_counts": mode_counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a candidate processed YOLO dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", default="raw", choices=sorted(PROCESS_MODES))
    parser.add_argument("--ir-mode", choices=sorted(PROCESS_MODES), default=None)
    parser.add_argument("--sar-mode", choices=sorted(PROCESS_MODES), default=None)
    parser.add_argument("--brightness-factor", type=float, default=None)
    args = parser.parse_args(argv)
    summary = make_processed_dataset(args.input, args.output, args.mode, args.brightness_factor, args.ir_mode, args.sar_mode)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
