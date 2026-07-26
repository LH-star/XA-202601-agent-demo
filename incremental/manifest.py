"""Incremental manifest loader and stage validator.

Responsibilities
----------------
* Parse ``docs/incremental_split_manifest.csv`` into structured
  ``IncrementalSample`` records.
* Resolve relative paths against the manifestʼs parent directory so
  the loader works regardless of the callerʼs ``cwd``.
* Validate and normalise the *stage* field — only explicitly registered
  incremental stages are accepted; prefix-based heuristics are rejected.
* Parse ``class_ids`` into a deduplicated, sorted tuple of non‑negative
  integers.  Illegal values raise ``ContractError``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Collection

from common.contracts import SceneLabel, SensorType, Split
from common.errors import ContractError

# ---------------------------------------------------------------------------
# Stage validation
# ---------------------------------------------------------------------------

_BASE_STAGES: frozenset[str] = frozenset({"base_train", "base_val", "base_test"})


def validate_stage(
    stage: str,
    allowed_incremental_stages: Collection[str] = (),
) -> str:
    """Return *stage* if it is an allowed base or explicitly registered stage.

    Parameters
    ----------
    stage:
        Raw stage string from the manifest.
    allowed_incremental_stages:
        Extra stage values that are permitted beyond the built‑in
        ``base_train / base_val / base_test`` set.  Stages whose name
        merely *starts with* ``incremental_`` are **not** automatically
        accepted — they must appear in this collection.

    Returns
    -------
    str
        The validated stage (unchanged).

    Raises
    ------
    ContractError
        If *stage* is not in the allowed set.
    """
    if not isinstance(stage, str) or not stage.strip():
        raise ContractError("stage must be a non-empty string")

    if stage in _BASE_STAGES:
        return stage

    if stage in allowed_incremental_stages:
        return stage

    raise ContractError(
        f"Unknown stage {stage!r}. "
        f"Allowed base stages: {sorted(_BASE_STAGES)}. "
        f"Allowed incremental stages: {sorted(allowed_incremental_stages)}."
    )


# ---------------------------------------------------------------------------
# IncrementalSample
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IncrementalSample:
    """One row of the incremental split manifest.

    All paths are resolved to absolute ``Path`` objects at load time so
    downstream code never needs to reason about the manifest location.
    """

    image_path: Path
    label_path: Path
    split: Split
    stage: str
    class_ids: tuple[int, ...]
    sensor_type: SensorType
    scene_label: SceneLabel

    # --- post-init guards (consistent with contracts_v1 style) ------------

    def __post_init__(self) -> None:
        if not isinstance(self.image_path, Path):
            raise ContractError("image_path must be a Path")
        if not isinstance(self.label_path, Path):
            raise ContractError("label_path must be a Path")
        if not isinstance(self.split, Split):
            raise ContractError(f"split must be a Split enum, got {type(self.split)}")
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ContractError("stage must be a non-empty string")
        if not isinstance(self.class_ids, tuple):
            raise ContractError("class_ids must be a tuple")
        for idx, cid in enumerate(self.class_ids):
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
                raise ContractError(
                    f"class_ids[{idx}] must be a non-negative integer, got {cid!r}"
                )
        if not isinstance(self.sensor_type, SensorType):
            raise ContractError(
                f"sensor_type must be a SensorType enum, got {type(self.sensor_type)}"
            )
        if not isinstance(self.scene_label, SceneLabel):
            raise ContractError(
                f"scene_label must be a SceneLabel enum, got {type(self.scene_label)}"
            )


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

_EXPECTED_COLUMNS: tuple[str, ...] = (
    "image_path",
    "label_path",
    "split",
    "stage",
    "class_ids",
    "sensor_type",
    "scene_label",
)

# Mapping from CSV string to Split enum.
_SPLIT_MAP: dict[str, Split] = {
    "train": Split.TRAIN,
    "val": Split.VAL,
    "test": Split.TEST,
    "incremental": Split.INCREMENTAL,
}


def _parse_class_ids(raw: str) -> tuple[int, ...]:
    """Parse a pipe‑separated list of non‑negative integers.

    Empty cells are treated as *no classes* (empty tuple).  Trailing
    separators (e.g. ``"1|"``) are rejected.
    """
    if not isinstance(raw, str):
        raise ContractError(f"class_ids must be a string, got {type(raw).__name__}")

    stripped = raw.strip()
    if stripped == "":
        return ()

    parts = stripped.split("|")
    ids: list[int] = []
    for part in parts:
        part = part.strip()
        if part == "":
            raise ContractError(
                f"class_ids contains an empty segment: {raw!r}"
            )
        try:
            value = int(part)
        except ValueError:
            raise ContractError(
                f"class_ids contains non-integer value {part!r} in {raw!r}"
            ) from None
        if value < 0:
            raise ContractError(
                f"class_ids contains negative value {value} in {raw!r}"
            )
        ids.append(value)

    # Deduplicate while preserving sort order.
    return tuple(sorted(set(ids)))


def _resolve_path(manifest_dir: Path, raw: str, *, column: str) -> Path:
    """Resolve a relative path from the CSV against *manifest_dir*."""
    if not isinstance(raw, str) or not raw.strip():
        raise ContractError(f"{column} must be a non-empty string")
    candidate = manifest_dir / raw
    resolved = candidate.resolve()
    return resolved


def load_incremental_manifest(path: str | Path) -> list[IncrementalSample]:
    """Load the tracked incremental manifest CSV.

    Parameters
    ----------
    path:
        Path to ``incremental_split_manifest.csv`` (or equivalent).

    Returns
    -------
    list[IncrementalSample]
        One sample per data row.  Paths are resolved to absolute ``Path``
        objects relative to the manifestʼs parent directory.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ContractError
        If the CSV is missing required columns, contains illegal values,
        or references a stage that fails :func:`validate_stage`.
    """
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_dir = manifest_path.parent

    samples: list[IncrementalSample] = []

    with manifest_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)

        if reader.fieldnames is None:
            raise ContractError("Manifest CSV has no header row")

        # Normalise header whitespace.
        actual = tuple(h.strip() for h in reader.fieldnames)
        if actual != _EXPECTED_COLUMNS:
            raise ContractError(
                f"Unexpected manifest columns. "
                f"Expected: {_EXPECTED_COLUMNS!r}, got: {actual!r}"
            )

        for row_num, row in enumerate(reader, start=2):  # header is line 1
            # --- detect missing columns (DictReader returns '' for missing) ---
            missing = [col for col in _EXPECTED_COLUMNS if col not in row or row[col] is None]
            if missing:
                raise ContractError(
                    f"Row {row_num}: missing columns {missing}"
                )

            raw_image = row["image_path"]
            raw_label = row["label_path"]
            raw_split = row["split"]
            raw_stage = row["stage"]
            raw_class_ids = row["class_ids"]
            raw_sensor = row["sensor_type"]
            raw_scene = row["scene_label"]

            # --- mandatory string fields -------------------------------------------------
            for col_name, raw_val in [
                ("image_path", raw_image),
                ("label_path", raw_label),
                ("split", raw_split),
                ("stage", raw_stage),
                ("sensor_type", raw_sensor),
                ("scene_label", raw_scene),
            ]:
                if not isinstance(raw_val, str) or not raw_val.strip():
                    raise ContractError(
                        f"Row {row_num}: {col_name} must be a non-empty string, "
                        f"got {raw_val!r}"
                    )

            # --- resolve paths -----------------------------------------------------------
            image_path = _resolve_path(manifest_dir, raw_image, column="image_path")
            label_path = _resolve_path(manifest_dir, raw_label, column="label_path")

            # --- split enum --------------------------------------------------------------
            split_lower = raw_split.strip().lower()
            if split_lower not in _SPLIT_MAP:
                raise ContractError(
                    f"Row {row_num}: unknown split {raw_split!r}. "
                    f"Allowed: {sorted(_SPLIT_MAP.keys())}"
                )
            split = _SPLIT_MAP[split_lower]

            # --- stage validation --------------------------------------------------------
            stage = validate_stage(raw_stage.strip())

            # --- class_ids ---------------------------------------------------------------
            class_ids = _parse_class_ids(raw_class_ids)

            # --- sensor_type enum --------------------------------------------------------
            try:
                sensor_type = SensorType(raw_sensor.strip().upper())
            except ValueError:
                raise ContractError(
                    f"Row {row_num}: unknown sensor_type {raw_sensor!r}. "
                    f"Allowed: {[s.value for s in SensorType]}"
                ) from None

            # --- scene_label enum --------------------------------------------------------
            try:
                scene_label = SceneLabel(raw_scene.strip().lower())
            except ValueError:
                raise ContractError(
                    f"Row {row_num}: unknown scene_label {raw_scene!r}. "
                    f"Allowed: {[s.value for s in SceneLabel]}"
                ) from None

            sample = IncrementalSample(
                image_path=image_path,
                label_path=label_path,
                split=split,
                stage=stage,
                class_ids=class_ids,
                sensor_type=sensor_type,
                scene_label=scene_label,
            )
            samples.append(sample)

    return samples
