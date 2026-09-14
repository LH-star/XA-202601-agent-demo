"""Build isolated YOLO data for an official incremental learning round.

The training source must be an official ``incremental_round_N`` manifest.
Base train/validation/test data are never valid incremental-training input.
The legacy ``allow_base_train`` argument remains only so older callers fail
with a clear validation error instead of silently changing behaviour.

Usage::

    from incremental.data_config import build_proxy_data_yaml

    build_proxy_data_yaml(
        manifest_path="docs/incremental_split_manifest.csv",
        output_path="artifacts/incremental/round_1/incremental_data.yaml",
        new_class_ids={3},
        old_class_ids={0, 1, 2},
        stage_filter={"incremental_round_1"},
    )
"""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Mapping

import yaml
from PIL import Image

from data_pipeline.image_processing import PROCESS_MODES, process_image
from incremental.manifest import _EXPECTED_COLUMNS, _parse_class_ids, validate_stage


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CANONICAL_CLASS_CONFIG = REPOSITORY_ROOT / "configs" / "data_split_v1.yaml"

# ---------------------------------------------------------------------------
# Sentinel: stages that must NEVER enter incremental training data.
# ---------------------------------------------------------------------------

FORBIDDEN_TRAINING_STAGES: frozenset[str] = frozenset({
    "base_train",
    "base_val",
    "base_test",
    "test",
    "val",
})

_INCREMENTAL_ROUND_PATTERN = re.compile(r"^incremental_round_[1-9][0-9]*$")


@dataclass(frozen=True, slots=True)
class _EligibleSample:
    image_path: Path
    label_path: Path
    class_ids: tuple[int, ...]
    sensor_type: str
    scene_label: str


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_stratified_holdout(
    samples: list[_EligibleSample],
    *,
    fraction: float,
    seed: int,
) -> tuple[list[_EligibleSample], list[_EligibleSample]]:
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("validation_seed must be an integer")
    if not samples:
        raise ValueError("validation holdout requires at least one eligible sample")

    strata: dict[tuple[str, str, tuple[int, ...]], list[_EligibleSample]] = defaultdict(list)
    for sample in samples:
        if not sample.sensor_type or not sample.scene_label:
            raise ValueError("validation holdout requires sensor_type and scene_label provenance")
        strata[(sample.sensor_type, sample.scene_label, sample.class_ids)].append(sample)

    selected_validation: set[_EligibleSample] = set()
    for key, stratum in sorted(strata.items()):
        if len(stratum) < 2:
            raise ValueError(f"validation stratum {key!r} requires at least two samples")
        validation_count = max(1, min(len(stratum) - 1, round(len(stratum) * fraction)))
        ordered = sorted(
            stratum,
            key=lambda sample: (
                hashlib.sha256(
                    f"{seed}:{sample.image_path.stem}".encode("utf-8")
                ).hexdigest(),
                sample.image_path.stem,
            ),
        )
        selected_validation.update(ordered[:validation_count])

    training = [sample for sample in samples if sample not in selected_validation]
    validation = [sample for sample in samples if sample in selected_validation]
    if set(training) & set(validation):
        raise RuntimeError("incremental train and validation samples overlap")
    all_classes = set().union(*(set(sample.class_ids) for sample in samples))
    train_classes = set().union(*(set(sample.class_ids) for sample in training))
    validation_classes = set().union(*(set(sample.class_ids) for sample in validation))
    if train_classes != all_classes or validation_classes != all_classes:
        raise ValueError("incremental train and validation class coverage is incomplete")
    return training, validation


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
        Retained only for CLI compatibility. It never permits base data.

    Raises
    ------
    SystemExit
        If *stage_filter* contains a forbidden or disallowed stage.
    """
    stage_set = set(stage_filter)
    if not stage_set:
        raise SystemExit("stage_filter must include one incremental_round_N stage")
    forbidden = stage_set & FORBIDDEN_TRAINING_STAGES
    if forbidden:
        raise SystemExit(
            f"Stage filter contains forbidden base/evaluation stages: "
            f"{sorted(forbidden)}. Incremental training may only consume "
            "official incremental_round_N data."
        )
    invalid = sorted(stage for stage in stage_set if not _INCREMENTAL_ROUND_PATTERN.fullmatch(stage))
    if invalid:
        raise SystemExit(
            f"Unrecognised stage(s) {invalid}. Only explicitly named "
            "incremental_round_N stages are allowed for training."
        )


def _class_name_mapping(names: object, *, source: Path) -> dict[int, str]:
    if not isinstance(names, list) or not names:
        raise ValueError(f"{source} must define a non-empty classes list")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"{source} classes must contain non-empty strings")
    normalized = [name.strip() for name in names]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{source} classes must not contain duplicates")
    return dict(enumerate(normalized))


def load_canonical_class_names() -> dict[int, str]:
    """Load base class names from the frozen split config, never literals."""
    try:
        raw = yaml.safe_load(_CANONICAL_CLASS_CONFIG.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(
            f"cannot read canonical class config: {_CANONICAL_CLASS_CONFIG}"
        ) from exc
    names = raw.get("classes") if isinstance(raw, dict) else None
    return _class_name_mapping(names, source=_CANONICAL_CLASS_CONFIG)


def load_class_names_file(path: str | Path) -> dict[int, str]:
    """Read an official ``classes.txt`` for a future incremental release."""
    classes_path = Path(path).resolve()
    try:
        lines = classes_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read official classes file: {classes_path}") from exc
    return _class_name_mapping([line.strip() for line in lines if line.strip()], source=classes_path)


def _merge_official_class_names(
    canonical_names: Mapping[int, str],
    supplied_names: Mapping[int, str] | None,
) -> dict[int, str]:
    """Add future class names while preventing silent base class remapping."""
    result = dict(canonical_names)
    if supplied_names is None:
        return result
    for class_id, class_name in supplied_names.items():
        if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
            raise ValueError("class_names keys must be non-negative integers")
        if not isinstance(class_name, str) or not class_name.strip():
            raise ValueError("class_names values must be non-empty strings")
        normalized_name = class_name.strip()
        canonical_name = canonical_names.get(class_id)
        if canonical_name is not None and canonical_name != normalized_name:
            raise ValueError(
                f"official class_names remap canonical class {class_id}: "
                f"expected {canonical_name!r}, got {normalized_name!r}"
            )
        result[class_id] = normalized_name
    if len(set(result.values())) != len(result):
        raise ValueError("class_names must not assign one name to multiple class IDs")
    return result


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
    *,
    preserve_old_labels: bool = False,
) -> tuple[int, int]:
    """Write declared labels, optionally retaining old-class supervision.

    Returns ``(kept_lines, removed_old_lines)``.
    """
    kept = 0
    removed_old = 0
    old_set = old_class_ids
    new_set = new_class_ids
    declared_classes = old_set | new_set

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with label_path.open("r", encoding="utf-8") as f_in, \
         output_path.open("w", encoding="utf-8") as f_out:
        for line_number, line in enumerate(f_in, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 5:
                raise ValueError(
                    f"malformed YOLO label at {label_path}:{line_number}: expected 5 fields"
                )
            try:
                cls_id = int(parts[0])
                coordinates = [float(value) for value in parts[1:]]
            except ValueError as exc:
                raise ValueError(
                    f"malformed YOLO label at {label_path}:{line_number}"
                ) from exc
            if cls_id < 0 or any(value < 0.0 or value > 1.0 for value in coordinates):
                raise ValueError(
                    f"invalid YOLO values at {label_path}:{line_number}"
                )
            if cls_id not in declared_classes:
                raise ValueError(
                    f"label class {cls_id} at {label_path}:{line_number} is not declared "
                    f"by old_class_ids or new_class_ids"
                )

            if cls_id in old_set and not preserve_old_labels:
                removed_old += 1
                continue

            if cls_id in new_set or preserve_old_labels:
                f_out.write(line)
                kept += 1

    return kept, removed_old


def _validate_image_processing(mode: str, sensor_type: str | None) -> tuple[str, str | None]:
    if mode not in PROCESS_MODES:
        raise ValueError(f"unknown image_process_mode: {mode}")
    if sensor_type is not None:
        sensor_type = sensor_type.strip().upper()
    if mode != "raw" and sensor_type not in {"IR", "SAR"}:
        raise ValueError("non-raw image_process_mode requires sensor_type IR or SAR")
    return mode, sensor_type


def build_proxy_data_yaml(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    new_class_ids: Collection[int],
    old_class_ids: Collection[int] = (),
    stage_filter: Collection[str] = (),
    allow_base_train: bool = False,
    class_names: Mapping[int, str] | None = None,
    image_process_mode: str = "raw",
    sensor_type: str | None = None,
    preserve_old_labels: bool = False,
    validation_fraction: float | None = None,
    validation_seed: int | None = None,
) -> dict:
    """Validate one official stage and build an isolated YOLO data.yaml.

    **Guard behaviour (mandatory, always active):**

    * Rejects forbidden stages (test/val variants) in *stage_filter*.
    * Rejects every base split, including ``base_train``.
    * Rejects unrecognised stages.

    The generated YOLO-compatible dataset contains:

    * ``train`` — a ``train_list.txt`` listing image paths.
    * ``nc``, ``names`` — total class count and name mapping.
    * ``source_is_official_incremental_round: true`` marker.
    * Isolated filtered labels in a sibling ``labels/train/`` directory.

    Parameters
    ----------
    manifest_path:
        Path to ``docs/incremental_split_manifest.csv``.
    output_path:
        Where to write the generated ``data.yaml``.
    new_class_ids:
        Unless preserving old labels, only samples containing these IDs are included.
    old_class_ids:
        Old class IDs, removed unless preserve_old_labels is True.
    preserve_old_labels:
        Keep all declared R2 labels and include old-only images. Defaults to
        False for legacy proxy filtering; never permits base-stage training.
    stage_filter:
        Exactly one or more explicitly named ``incremental_round_N`` stages.
    allow_base_train:
        Retained for API compatibility; it never enables base data.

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
    image_process_mode, sensor_type = _validate_image_processing(image_process_mode, sensor_type)
    if old_set & new_set:
        raise ValueError("old_class_ids and new_class_ids must not overlap")

    # ---- Stage guards (always active) --------------------------------------
    _validate_training_stages(stage_set, allow_base_train=allow_base_train)

    # ---- Count eligible samples --------------------------------------------
    eligible_samples: list[_EligibleSample] = []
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

            if raw_stage not in stage_set:
                continue

            class_ids = set(_parse_class_ids(raw_class_ids))
            if not preserve_old_labels and not (class_ids & new_set):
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

            raw_label = (row.get("label_path") or "").strip()
            if not raw_label:
                raise ValueError(f"label_path is required for incremental training: {img_path}")
            lbl_path = _resolve_manifest_relative_path(
                manifest_dir, raw_label, column="label_path"
            )
            if not lbl_path.is_file():
                missing.append(str(lbl_path))
                continue
            eligible_samples.append(
                _EligibleSample(
                    image_path=img_path,
                    label_path=lbl_path,
                    class_ids=tuple(sorted(class_ids)),
                    sensor_type=(row.get("sensor_type") or "").strip().upper(),
                    scene_label=(row.get("scene_label") or "").strip().lower(),
                )
            )

    all_class_ids = old_set | new_set
    total_classes = max(all_class_ids) + 1
    known_names = _merge_official_class_names(load_canonical_class_names(), class_names)
    unknown_name_ids = sorted(all_class_ids - set(known_names))
    if unknown_name_ids:
        raise ValueError(
            "class_names must supply names from the official dataset configuration "
            f"for class IDs {unknown_name_ids}"
        )
    names = {class_id: known_names[class_id] for class_id in range(total_classes)}

    # ---- Materialise an isolated YOLO-compatible image/label view ---------
    dataset_root = output_path.parent / "proxy_dataset"
    if preserve_old_labels and (output_path.exists() or dataset_root.exists()):
        raise ValueError(
            "incremental data artifact already exists; use a new output directory"
        )
    validation_enabled = validation_fraction is not None
    if validation_enabled:
        if validation_seed is None:
            raise ValueError("validation_seed is required with validation_fraction")
        training_samples, validation_samples = _build_stratified_holdout(
            eligible_samples,
            fraction=validation_fraction,
            seed=validation_seed,
        )
    else:
        training_samples = eligible_samples
        validation_samples = []

    images_train_dir = dataset_root / "images" / "train"
    labels_train_dir = dataset_root / "labels" / "train"
    images_train_dir.mkdir(parents=True, exist_ok=True)
    labels_train_dir.mkdir(parents=True, exist_ok=True)
    train_list_path = dataset_root / "train_list.txt"
    val_list_path = dataset_root / "val_list.txt"
    removed_old_labels = 0
    materialised_images: dict[str, list[Path]] = {"train": [], "val": []}
    seen_stems: set[str] = set()

    for split_name, samples in (("train", training_samples), ("val", validation_samples)):
        images_dir = dataset_root / "images" / split_name
        labels_dir = dataset_root / "labels" / split_name
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            image_path = sample.image_path
            label_path = sample.label_path
            if image_path.stem in seen_stems:
                raise ValueError(f"duplicate image stem in incremental manifest: {image_path.stem}")
            seen_stems.add(image_path.stem)
            isolated_image = images_dir / image_path.name
            isolated_label = labels_dir / f"{image_path.stem}.txt"
            kept_labels, removed_old = _filter_yolo_label(
                label_path, isolated_label, new_set, old_set,
                preserve_old_labels=preserve_old_labels,
            )
            if kept_labels == 0 and not preserve_old_labels:
                isolated_label.unlink(missing_ok=True)
                raise ValueError(
                    f"incremental label has no declared new-class annotation: {label_path}"
                )
            if image_process_mode == "raw":
                shutil.copy2(image_path, isolated_image)
            else:
                with Image.open(image_path) as source_image:
                    processed_image = process_image(
                        source_image.copy(), image_process_mode, sensor=sensor_type or "UNKNOWN"
                    )
                processed_image.save(isolated_image)
            materialised_images[split_name].append(isolated_image.resolve())
            removed_old_labels += removed_old

    with train_list_path.open("w", encoding="utf-8") as handle:
        for image_path in materialised_images["train"]:
            handle.write(image_path.as_posix() + "\n")
    if validation_enabled:
        with val_list_path.open("w", encoding="utf-8") as handle:
            for image_path in materialised_images["val"]:
                handle.write(image_path.as_posix() + "\n")

    validation_split = None
    if validation_enabled:
        validation_split = {
            "strategy": "stratified_holdout_v1",
            "fraction": float(validation_fraction),
            "seed": validation_seed,
            "train_images": len(materialised_images["train"]),
            "val_images": len(materialised_images["val"]),
            "train_class_ids": sorted(set().union(*(set(sample.class_ids) for sample in training_samples))),
            "val_class_ids": sorted(set().union(*(set(sample.class_ids) for sample in validation_samples))),
            "train_list_sha256": _sha256_path(train_list_path),
            "val_list_sha256": _sha256_path(val_list_path),
        }

    # ---- Write data YAML ---------------------------------------------------
    data_config = {
        "path": dataset_root.as_posix(),
        "train": train_list_path.as_posix(),
        "val": (val_list_path if validation_enabled else train_list_path).as_posix(),
        "test": (val_list_path if validation_enabled else train_list_path).as_posix(),
        "nc": total_classes,
        "names": names,
        "source_is_official_incremental_round": True,
        "preserve_old_labels": preserve_old_labels,
        "old_class_ids": sorted(old_set),
        "new_class_ids": sorted(new_set),
        "stage_filter": sorted(stage_set),
        "labels_root": labels_train_dir.as_posix(),
        "image_process_mode": image_process_mode,
        "sensor_type": sensor_type,
    }
    if validation_split is not None:
        data_config["validation_split"] = validation_split

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_config, fh, default_flow_style=False, allow_unicode=True)

    return {
        "train_images": len(materialised_images["train"]),
        "val_images": len(materialised_images["val"]),
        "missing": missing,
        "total_classes": total_classes,
        "old_class_count": len(old_set),
        "new_class_count": len(new_set),
        "filtered_old_labels": removed_old_labels,
        "preserve_old_labels": preserve_old_labels,
        "proxy_labels_dir": str(labels_train_dir),
        "allow_base_train": False,
        "image_process_mode": image_process_mode,
        "sensor_type": sensor_type,
        "output_path": str(output_path),
        "validation_split": validation_split,
    }
