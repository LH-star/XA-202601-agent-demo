"""Development-only grouped folds for scene-model candidate selection."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path


_REQUIRED_FIELDS = {"filename", "split", "group", "sensor_type", "scene_label"}
_DEVELOPMENT_SPLITS = {"train", "val"}
_ALLOWED_SPLITS = _DEVELOPMENT_SPLITS | {"test"}
GroupKey = tuple[str, str, str]
StratumKey = tuple[str, str]


class GroupValidationError(ValueError):
    """Raised when a canonical split cannot safely form development folds."""


@dataclass(frozen=True, slots=True)
class DevelopmentGroupFold:
    """One development fold containing immutable filename and group assignments."""

    fold_index: int
    training_filenames: tuple[str, ...]
    validation_filenames: tuple[str, ...]
    validation_group_keys: tuple[GroupKey, ...]


def _normalized_row(row: dict[str, str | None]) -> dict[str, str]:
    normalized = {field: (row.get(field) or "").strip() for field in _REQUIRED_FIELDS}
    if not all(normalized.values()):
        raise GroupValidationError("manifest contains an empty required field")
    if normalized["split"] not in _ALLOWED_SPLITS:
        raise GroupValidationError("manifest contains an unsupported split")
    return normalized


def _stable_order_key(seed: int, key: GroupKey) -> str:
    payload = ":".join((str(seed), *key)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_groups(manifest_path: Path) -> tuple[dict[GroupKey, list[str]], set[str]]:
    try:
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = set(reader.fieldnames or ())
            if not _REQUIRED_FIELDS.issubset(fieldnames):
                raise GroupValidationError("manifest has missing required fields")

            filenames: set[str] = set()
            split_by_group: dict[GroupKey, set[str]] = defaultdict(set)
            filenames_by_group: dict[GroupKey, list[str]] = defaultdict(list)
            development_filenames: set[str] = set()
            for raw_row in reader:
                row = _normalized_row(raw_row)
                filename = row["filename"]
                if filename in filenames:
                    raise GroupValidationError("manifest contains duplicate filenames")
                filenames.add(filename)
                group_key = (row["sensor_type"], row["scene_label"], row["group"])
                split_by_group[group_key].add(row["split"])
                if row["split"] in _DEVELOPMENT_SPLITS:
                    filenames_by_group[group_key].append(filename)
                    development_filenames.add(filename)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise GroupValidationError(f"cannot read split manifest: {manifest_path}") from exc

    if not development_filenames:
        raise GroupValidationError("manifest has no development rows")
    for group_key, splits in split_by_group.items():
        if splits & _DEVELOPMENT_SPLITS and "test" in splits:
            raise GroupValidationError("composite group crosses development and test boundary")
    return filenames_by_group, development_filenames


def build_development_group_folds(
    manifest_path: str | Path,
    *,
    fold_count: int = 3,
    seed: int = 20260705,
) -> tuple[DevelopmentGroupFold, ...]:
    """Build deterministic development folds without consuming fixed test rows."""
    if isinstance(fold_count, bool) or not isinstance(fold_count, int) or fold_count <= 0:
        raise GroupValidationError("fold_count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise GroupValidationError("seed must be an integer")

    filenames_by_group, development_filenames = _read_groups(Path(manifest_path))
    groups_by_stratum: dict[StratumKey, list[GroupKey]] = defaultdict(list)
    for group_key in filenames_by_group:
        groups_by_stratum[group_key[:2]].append(group_key)

    for stratum, group_keys in groups_by_stratum.items():
        if len(group_keys) < fold_count:
            raise GroupValidationError(
                f"stratum {stratum!r} requires at least {fold_count} development groups"
            )

    validation_groups: list[set[GroupKey]] = [set() for _ in range(fold_count)]
    for stratum in sorted(groups_by_stratum):
        ordered = sorted(groups_by_stratum[stratum], key=lambda key: _stable_order_key(seed, key))
        for index, group_key in enumerate(ordered):
            validation_groups[index % fold_count].add(group_key)

    folds: list[DevelopmentGroupFold] = []
    for fold_index, group_keys in enumerate(validation_groups):
        validation_filenames = tuple(
            sorted(filename for key in group_keys for filename in filenames_by_group[key])
        )
        validation_set = set(validation_filenames)
        training_filenames = tuple(sorted(development_filenames - validation_set))
        folds.append(
            DevelopmentGroupFold(
                fold_index=fold_index,
                training_filenames=training_filenames,
                validation_filenames=validation_filenames,
                validation_group_keys=tuple(sorted(group_keys)),
            )
        )
    return tuple(folds)
