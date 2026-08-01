"""Validate the canonical manifest used to build sensor-specific YOLO views."""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SPLITS = ("train", "val", "test")
SENSORS = ("IR", "SAR")

EXPECTED_TOTAL_COUNTS = {"train": 540, "val": 104, "test": 106}
EXPECTED_SENSOR_COUNTS = {
    "IR": {"train": 380, "val": 77, "test": 83},
    "SAR": {"train": 160, "val": 27, "test": 23},
}

REQUIRED_FIELDS = {
    "filename",
    "split",
    "group",
    "sensor_type",
    "scene_label",
    "image_sha256",
    "label_sha256",
}

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CanonicalRecord:
    filename: str
    split: str
    sensor_type: str
    image_sha256: str
    label_sha256: str


def _read_canonical_manifest(path: str | Path) -> list[CanonicalRecord]:
    """Read and validate the fixed canonical manifest contract."""
    manifest_path = Path(path).resolve()
    try:
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or set(reader.fieldnames) != REQUIRED_FIELDS:
                raise ValueError(
                    f"{manifest_path}: expected manifest fields {sorted(REQUIRED_FIELDS)}, "
                    f"got {reader.fieldnames}"
                )
            rows = list(reader)
    except csv.Error as exc:
        raise ValueError(f"{manifest_path}: invalid CSV: {exc}") from exc

    records: list[CanonicalRecord] = []
    seen_exact: set[tuple[str, str]] = set()
    seen_casefold: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        filename = row["filename"]
        split = row["split"]
        sensor_type = row["sensor_type"]
        image_sha256 = row["image_sha256"]
        label_sha256 = row["label_sha256"]

        if not filename or filename in {".", ".."} or "/" in filename or "\\" in filename:
            raise ValueError(f"{manifest_path}:{row_number}: filename must be a plain filename")
        if split not in SPLITS:
            raise ValueError(f"{manifest_path}:{row_number}: invalid split {split!r}")
        if sensor_type not in SENSORS:
            raise ValueError(f"{manifest_path}:{row_number}: invalid sensor_type {sensor_type!r}")
        if not _SHA256_RE.fullmatch(image_sha256):
            raise ValueError(f"{manifest_path}:{row_number}: invalid image_sha256")
        if not _SHA256_RE.fullmatch(label_sha256):
            raise ValueError(f"{manifest_path}:{row_number}: invalid label_sha256")

        exact_identity = (split, filename)
        casefold_identity = (split.casefold(), filename.casefold())
        if exact_identity in seen_exact or casefold_identity in seen_casefold:
            raise ValueError(
                f"{manifest_path}:{row_number}: duplicate canonical filename {split}/{filename}"
            )
        seen_exact.add(exact_identity)
        seen_casefold.add(casefold_identity)
        records.append(CanonicalRecord(filename, split, sensor_type, image_sha256, label_sha256))
    return records


def _validate_fixed_counts(records: list[CanonicalRecord]) -> None:
    """Require the repository's fixed per-split and per-sensor sample totals."""
    actual_totals = dict(Counter(record.split for record in records))
    if actual_totals != EXPECTED_TOTAL_COUNTS:
        raise ValueError(
            f"fixed total counts mismatch: expected {EXPECTED_TOTAL_COUNTS}, actual {actual_totals}"
        )

    actual_sensor_counts = {
        sensor: dict(
            Counter(record.split for record in records if record.sensor_type == sensor)
        )
        for sensor in SENSORS
    }
    if actual_sensor_counts != EXPECTED_SENSOR_COUNTS:
        raise ValueError(
            "fixed sensor counts mismatch: "
            f"expected {EXPECTED_SENSOR_COUNTS}, actual {actual_sensor_counts}"
        )
