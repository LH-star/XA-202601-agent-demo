"""Build YOLO‑format ``data.yaml`` for proxy incremental training.

This module reads ``docs/incremental_split_manifest.csv``, validates stage
configuration, and when called with *allow_base_train=True* generates a
YOLO‑compatible dataset descriptor with filtered labels (old-class
annotations stripped).

**Important proxy constraint:** When *allow_base_train* is ``False``
(the default), ``base_train`` rows are only counted for reporting but
are **not** written into the training data YAML.  This ensures that
proxy experiments do not accidentally consume base training images or
labels.  Use ``--synthetic-smoke`` for pipeline validation, or wait for
official ``incremental_round_N`` data to arrive.

Stage guards
------------
* ``base_test`` / ``test`` → **rejected** (evaluation-only split).
* ``base_val`` / ``val`` → **rejected** (evaluation-only split).
* Unregistered stages → **rejected**.
* ``base_train`` → accepted only when *allow_base_train=True*.

Usage (proxy phase)::

    from incremental.data_config import build_proxy_data_yaml

    build_proxy_data_yaml(
        manifest_path="docs/incremental_split_manifest.csv",
        output_path="artifacts/incremental/proxy_round_1/proxy_data.yaml",
        new_class_ids={3},
        old_class_ids={0, 1, 2},
        stage_filter={"base_train"},
        allow_base_train=True,   # explicit opt-in for proxy
    )
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Collection

import yaml

from incremental.manifest import _EXPECTED_COLUMNS, _parse_class_ids, validate_stage

# ---------------------------------------------------------------------------
# Sentinel: stages that must NEVER enter incremental training data.
# ---------------------------------------------------------------------------

FORBIDDEN_TRAINING_STAGES: frozenset[str] = frozenset({
    "base_test",
    "test",
    "base_val",
    "val",
})

# Known base stages.
_ALLOWED_BASE_TRAINING_STAGES: frozenset[str] = frozenset({"base_train"})


def _validate_training_stages(
    stage_filter: Collection[str],
    *,
    allow_base_train: bool = False,
) -> None:
    """Reject any stage that must not appear in training data.

    Parameters
    ----------
    stage_filter:
        Stage set to validate.
    allow_base_train:
        If ``False``, ``"base_train"`` is also rejected (no base data
        may enter proxy training).

    Raises
    ------
    SystemExit
        If *stage_filter* contains a forbidden or disallowed stage.
    """
    stage_set = set(stage_filter)
    forbidden = stage_set & FORBIDDEN_TRAINING_STAGES
    if forbidden:
        raise SystemExit(
            f"Stage filter contains forbidden evaluation-only stages: "
            f"{sorted(forbidden)}.  Training must only use allowed "
            f"training stages (base_train or registered incremental rounds)."
        )
    if not allow_base_train:
        base_in_filter = stage_set & _ALLOWED_BASE_TRAINING_STAGES
        if base_in_filter:
            raise SystemExit(
                f"Stage filter contains base_train={sorted(base_in_filter)} "
                f"but allow_base_train=False.  Proxy experiments must not "
                f"train on base data.  Use --synthetic-smoke for pipeline "
                f"validation, or set allow_base_train=True with explicit "
                f"acknowledgement that results are proxy-only."
            )
    unknown = stage_set - _ALLOWED_BASE_TRAINING_STAGES - FORBIDDEN_TRAINING_STAGES
    for stage in sorted(unknown):
        if not stage.startswith("incremental"):
            raise SystemExit(
                f"Unrecognised stage {stage!r} in stage_filter. "
                f"Only 'base_train' and registered 'incremental_round_N' "
                f"stages are allowed for training."
            )


# Sentinel value that the YOLO data.yaml loader ignores.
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
    """Resolve a relative path from the manifest CSV against *manifest_dir*."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{column} must be a non-empty string")
    raw_path = Path(raw)
    if raw_path.is_absolute():
        return raw_path
    return (manifest_dir / raw_path).resolve()


def _filter_yolo_label(
    label_path: Path,
    output_path: Path,
    new_class_ids: set[int],
    old_class_ids: set[int],
) -> int:
    """Write a copy of *label_path* with old-class lines removed.

    Returns the number of kept (new-class) lines.
    """
    kept = 0
    warned_old = 0
    old_set = old_class_ids
    new_set = new_class_ids

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with label_path.open("r", encoding="utf-8") as f_in, \
         output_path.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if not parts:
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                continue

            if cls_id in old_set:
                warned_old += 1
                continue

            if cls_id in new_set:
                f_out.write(line)
                kept += 1

    if warned_old > 0:
        print(
            f"  ⚠  Filtered {warned_old} old-class label lines from "
            f"{label_path.name} → {output_path.name}"
        )

    return kept


def build_proxy_data_yaml(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    new_class_ids: Collection[int],
    old_class_ids: Collection[int] = (),
    stage_filter: Collection[str] = ("base_train",),
    allow_base_train: bool = False,
) -> dict:
    """Validate stage configuration and optionally build a YOLO data.yaml.

    **Guard behaviour (mandatory, always active):**

    * Rejects forbidden stages (test/val variants) in *stage_filter*.
    * Rejects ``base_train`` when *allow_base_train* is ``False``
      (the default — proxy experiments must opt in explicitly).
    * Rejects unrecognised stages.

    When *allow_base_train* is ``True``, a YOLO‑compatible dataset is
    generated with:

    * ``train`` — a ``train_list.txt`` listing image paths.
    * ``nc``, ``names`` — total class count and name mapping.
    * ``proxy_experiment: true`` marker.
    * Filtered proxy labels (old-class lines removed) in a
      ``proxy_dataset/labels/train/`` directory.

    Parameters
    ----------
    manifest_path:
        Path to ``docs/incremental_split_manifest.csv``.
    output_path:
        Where to write the generated ``data.yaml``.
    new_class_ids:
        Only samples containing ≥ 1 of these class IDs are included.
    old_class_ids:
        Old class IDs — filtered out of training labels.
    stage_filter:
        Allowed stages.  Must not contain forbidden stages.
    allow_base_train:
        If ``True``, ``"base_train"`` rows are included in the output.
        Default ``False`` — proxy experiments should use synthetic smoke
        or wait for official incremental data.

    Returns
    -------
    dict
        Summary with keys ``train_images``, ``missing``, ``total_classes``,
        ``old_class_count``, ``new_class_count``, ``output_path``.
    """
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()

    new_set = set(new_class_ids)
    if not new_set:
        raise ValueError("new_class_ids must not be empty")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_dir = manifest_path.parent
    old_set = set(old_class_ids)
    stage_set = set(stage_filter)

    # ---- Stage guards (always active) --------------------------------------
    _validate_training_stages(stage_set, allow_base_train=allow_base_train)

    # ---- Count eligible samples --------------------------------------------
    train_image_paths: list[str] = []
    missing: list[str] = []
    train_label_paths: list[Path] = []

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

            if raw_stage not in stage_set:
                continue

            class_ids = set(_parse_class_ids(raw_class_ids))
            if not (class_ids & new_set):
                continue

            if raw_stage in FORBIDDEN_TRAINING_STAGES:
                raise SystemExit(
                    f"Internal error: stage {raw_stage!r} passed filter but "
                    f"is in FORBIDDEN_TRAINING_STAGES."
                )

            raw_image = (row.get("image_path") or "").strip()
            if not raw_image:
                continue
            img_path = _resolve_manifest_relative_path(
                manifest_dir, raw_image, column="image_path"
            )
            if not img_path.is_file():
                missing.append(str(img_path))
                continue

            train_image_paths.append(str(img_path))

            raw_label = (row.get("label_path") or "").strip()
            if raw_label:
                lbl_path = _resolve_manifest_relative_path(
                    manifest_dir, raw_label, column="label_path"
                )
                train_label_paths.append(lbl_path)

    # Build name mapping for YOLO
    total_classes = len(old_set) + len(new_set)
    names: dict[int, str] = {}
    for idx, cid in enumerate(sorted(old_set)):
        names[idx] = _YOLO_NAMES.get(cid, f"class_{cid}")
    for idx, cid in enumerate(sorted(new_set), start=len(old_set)):
        names[idx] = _YOLO_NAMES.get(cid, f"class_{cid}")

    # ---- Generate proxy dataset files when base_train is allowed -----------
    proxy_labels_dir: str | None = None
    train_list_path: Path | None = None
    total_filtered_old_lines = 0

    if allow_base_train and train_image_paths:
        dataset_root = output_path.parent / "proxy_dataset"
        labels_train_dir = dataset_root / "labels" / "train"
        labels_train_dir.mkdir(parents=True, exist_ok=True)

        train_list_path = dataset_root / "train_list.txt"
        with train_list_path.open("w", encoding="utf-8") as f:
            for p in train_image_paths:
                f.write(p + "\n")

        # Generate filtered labels (match image stem for YOLO auto-discovery)
        for img_path_str, lbl_path in zip(train_image_paths, train_label_paths):
            if lbl_path.is_file():
                img_stem = Path(img_path_str).stem
                proxy_lbl = labels_train_dir / f"{img_stem}.txt"
                kept = _filter_yolo_label(lbl_path, proxy_lbl, new_set, old_set)
                total_filtered_old_lines += kept

        proxy_labels_dir = str(labels_train_dir)

    # ---- Write data YAML ---------------------------------------------------
    yaml_dir = output_path.parent

    if allow_base_train and train_list_path is not None:
        train_field = str(train_list_path)
    else:
        train_field = str(yaml_dir / "proxy_train")  # placeholder

    data_config = {
        "path": str(yaml_dir),
        "train": train_field,
        "val": str(yaml_dir / "proxy_val"),   # placeholder
        "test": str(yaml_dir / "proxy_test"),  # placeholder
        "nc": total_classes,
        "names": names,
        "proxy_experiment": True,
        "old_class_ids": sorted(old_set),
        "new_class_ids": sorted(new_set),
        "stage_filter": sorted(stage_set),
        "allow_base_train": allow_base_train,
    }
    if proxy_labels_dir:
        data_config["proxy_labels_dir"] = proxy_labels_dir

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_config, fh, default_flow_style=False, allow_unicode=True)

    return {
        "train_images": len(train_image_paths),
        "missing": missing,
        "total_classes": total_classes,
        "old_class_count": len(old_set),
        "new_class_count": len(new_set),
        "filtered_old_labels": total_filtered_old_lines,
        "proxy_labels_dir": proxy_labels_dir,
        "allow_base_train": allow_base_train,
        "output_path": str(output_path),
    }
