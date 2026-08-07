"""Build YOLO‑format ``data.yaml`` for proxy incremental training.

This module reads ``docs/incremental_split_manifest.csv``, filters rows
whose ``class_ids`` intersect the requested *new_class_ids* and whose
``stage`` is in the allowed set, then writes a YOLO‑compatible dataset
descriptor referencing the same image/label paths already used by the
base detectors.  **No base images or labels are read** — we only check
that the referenced files exist on disk.

Usage (proxy phase)::

    from incremental.data_config import build_proxy_data_yaml
    build_proxy_data_yaml(
        manifest_path="docs/incremental_split_manifest.csv",
        output_path="artifacts/incremental/proxy_round_1/proxy_data.yaml",
        new_class_ids={3},
        old_class_ids={0, 1, 2},
        stage_filter={"base_train"},
    )
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Collection

import yaml

from incremental.manifest import _EXPECTED_COLUMNS, _parse_class_ids, validate_stage


# Sentinel value that the YOLO data.yaml loader ignores.
# We repurpose nc=total_class_count so that ultralytics sees the right
# number of output channels after head extension.
_YOLO_NAMES: dict[int, str] = {
    0: "soldier",
    1: "small_aircraft",
    2: "warship",
    3: "tank",
}


def _resolve_manifest_relative_path(
    manifest_dir: Path,
    raw: str,
    *,
    column: str,
) -> Path:
    """Resolve a relative path from the manifest CSV against *manifest_dir*.

    This mirrors :func:`incremental.manifest._resolve_path` but does **not**
    reject absolute paths — it only resolves and returns a ``Path``.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{column} must be a non-empty string")
    raw_path = Path(raw)
    if raw_path.is_absolute():
        return raw_path
    return (manifest_dir / raw_path).resolve()


def build_proxy_data_yaml(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    new_class_ids: Collection[int],
    old_class_ids: Collection[int] = (),
    stage_filter: Collection[str] = ("base_train",),
) -> dict:
    """Build a YOLO ``data.yaml`` that references only *new_class_ids* samples.

    Parameters
    ----------
    manifest_path:
        Path to ``docs/incremental_split_manifest.csv``.
    output_path:
        Where to write the generated ``data.yaml``.
    new_class_ids:
        Only samples that contain at least one of these class IDs are
        included in the training set.
    old_class_ids:
        Old class IDs (for documentation / name mapping only — they are
        excluded from the training set unless they also appear in
        *new_class_ids*).
    stage_filter:
        Only rows whose ``stage`` is in this set are considered.
        Default: ``{"base_train"}``.

    Returns
    -------
    dict
        Summary with keys ``train_images``, ``missing``, ``total_classes``,
        ``old_class_count``, ``new_class_count``.
    """
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_dir = manifest_path.parent
    new_set = set(new_class_ids)
    old_set = set(old_class_ids)
    stage_set = set(stage_filter)

    if not new_set:
        raise ValueError("new_class_ids must not be empty")

    # Collect training image paths (absolute) for new-class samples.
    train_images: list[str] = []
    missing: list[str] = []

    with manifest_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("Manifest CSV has no header row")
        actual = tuple(h.strip() for h in reader.fieldnames)
        if actual != _EXPECTED_COLUMNS:
            raise ValueError(
                f"Unexpected manifest columns. Expected {_EXPECTED_COLUMNS}, got {actual}"
            )

        for row in reader:
            raw_stage = (row.get("stage") or "").strip()
            raw_class_ids = row.get("class_ids") or ""

            # Validate stage
            if raw_stage not in stage_set:
                continue

            # Parse class IDs
            class_ids = set(_parse_class_ids(raw_class_ids))

            # Only include samples that contain at least one NEW class
            if not (class_ids & new_set):
                continue

            # Resolve image path
            raw_image = (row.get("image_path") or "").strip()
            if not raw_image:
                continue
            img_path = _resolve_manifest_relative_path(
                manifest_dir, raw_image, column="image_path"
            )

            if not img_path.is_file():
                missing.append(str(img_path))
            else:
                train_images.append(str(img_path))

    # Build name mapping for YOLO
    total_classes = len(old_set) + len(new_set)
    names: dict[int, str] = {}
    for idx, cid in enumerate(sorted(old_set)):
        names[idx] = _YOLO_NAMES.get(cid, f"class_{cid}")
    for idx, cid in enumerate(sorted(new_set), start=len(old_set)):
        names[idx] = _YOLO_NAMES.get(cid, f"class_{cid}")

    # Write proxy data YAML — YOLO expects paths relative to the YAML itself,
    # so we write absolute paths in the YAML for simplicity (ultralytics
    # resolves them correctly).
    yaml_dir = output_path.parent
    data_config = {
        "path": str(yaml_dir),
        "train": sorted(train_images),  # absolute paths
        "val": str(yaml_dir / "proxy_val"),  # placeholder — val not used in proxy
        "test": str(yaml_dir / "proxy_test"),  # placeholder
        "nc": total_classes,
        "names": names,
        # Metadata for downstream consumers
        "proxy_experiment": True,
        "old_class_ids": sorted(old_set),
        "new_class_ids": sorted(new_set),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_config, fh, default_flow_style=False, allow_unicode=True)

    return {
        "train_images": len(train_images),
        "missing": missing,
        "total_classes": total_classes,
        "old_class_count": len(old_set),
        "new_class_count": len(new_set),
        "output_path": str(output_path),
    }
