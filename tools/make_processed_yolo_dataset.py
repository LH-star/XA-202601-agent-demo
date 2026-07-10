"""Create candidate processed YOLO datasets without changing labels."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Sequence

import yaml
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PROCESS_PARAMS: dict[str, dict[str, object]] = {
    "raw": {"operation": "copy"},
    "clahe": {"operation": "clahe", "clip_limit": 2.0, "tile_grid_size": 8},
    "denoise": {"operation": "median_filter", "median_filter_size": 3},
    "denoise_light": {"operation": "median_filter", "median_filter_size": 3},
    "denoise_medium": {"operation": "median_filter", "median_filter_size": 5},
    "denoise_strong": {"operation": "median_filter", "median_filter_size": 7},
    "sharpen": {"operation": "unsharp_mask", "radius": 1.2, "percent": 150, "threshold": 3},
    "brightness": {"operation": "brightness", "factor": 1.12},
    "clahe_denoise": {"operation": "clahe_then_median_filter", "clip_limit": 2.0, "median_filter_size": 3},
}
PROCESS_MODES = set(PROCESS_PARAMS)


def _apply_clahe_like(image: Image.Image) -> Image.Image:
    try:
        import cv2  # type: ignore
        import numpy as np

        array = np.array(image)
        if array.ndim == 2:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return Image.fromarray(clahe.apply(array))
        if array.ndim == 3:
            rgb = array[:, :, :3]
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            merged = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
            out = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
            if array.shape[2] == 4:
                out = np.dstack([out, array[:, :, 3]])
            return Image.fromarray(out)
    except Exception:
        pass

    if image.mode in {"L", "RGB"}:
        return ImageOps.equalize(image)
    converted = ImageOps.equalize(image.convert("RGB"))
    return converted.convert(image.mode) if image.mode != "RGBA" else Image.merge("RGBA", (*converted.split(), image.getchannel("A")))


def process_image(image: Image.Image, mode: str, brightness_factor: float = 1.12) -> Image.Image:
    if mode == "raw":
        return image.copy()
    if mode == "clahe":
        return _apply_clahe_like(image)
    if mode in {"denoise", "denoise_light", "denoise_medium", "denoise_strong"}:
        size = int(PROCESS_PARAMS[mode]["median_filter_size"])
        return image.filter(ImageFilter.MedianFilter(size=size))
    if mode == "sharpen":
        return image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=150, threshold=3))
    if mode == "brightness":
        return ImageEnhance.Brightness(image).enhance(brightness_factor)
    if mode == "clahe_denoise":
        return process_image(process_image(image, "clahe", brightness_factor), "denoise", brightness_factor)
    raise ValueError(f"unknown process mode: {mode}")


def _sensor_from_filename(image_path: Path) -> str:
    first_part = image_path.stem.lower().split("_", 1)[0]
    if first_part == "ir":
        return "IR"
    if first_part == "sar":
        return "SAR"
    return "unknown"


def _effective_mode_for_image(image_path: Path, mode: str, ir_mode: str | None, sar_mode: str | None) -> str:
    sensor = _sensor_from_filename(image_path)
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
    brightness_factor: float = 1.12,
    ir_mode: str | None = None,
    sar_mode: str | None = None,
) -> dict[str, object]:
    if mode not in PROCESS_MODES:
        raise ValueError(f"mode must be one of {sorted(PROCESS_MODES)}")
    if ir_mode is not None and ir_mode not in PROCESS_MODES:
        raise ValueError(f"ir_mode must be one of {sorted(PROCESS_MODES)}")
    if sar_mode is not None and sar_mode not in PROCESS_MODES:
        raise ValueError(f"sar_mode must be one of {sorted(PROCESS_MODES)}")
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
                with Image.open(image_path) as image:
                    effective_mode = _effective_mode_for_image(image_path, mode, ir_mode, sar_mode)
                    processed = process_image(image, effective_mode, brightness_factor)
                    processed.save(out_dir / image_path.name)
                sensor = _sensor_from_filename(image_path)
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
        f"Brightness factor: {brightness_factor}",
        "",
        "Labels were copied without modification. No IR/SAR paired or synchronized augmentation was applied.",
        "",
        "## Parameters",
        "",
    ]
    for process_mode in sorted(set(effective_modes.values()) | {mode}):
        report.append(f"### {process_mode}")
        for key, value in PROCESS_PARAMS[process_mode].items():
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
    parser.add_argument("--brightness-factor", type=float, default=1.12)
    args = parser.parse_args(argv)
    summary = make_processed_dataset(args.input, args.output, args.mode, args.brightness_factor, args.ir_mode, args.sar_mode)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
