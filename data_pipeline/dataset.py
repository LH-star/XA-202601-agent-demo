"""Reusable Dataset templates for detection and scene classification."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from PIL import Image

from data_pipeline.manifest_paths import resolve_manifest_path

try:
    from torch.utils.data import Dataset as TorchDataset
except Exception:
    TorchDataset = object  # type: ignore


Mode = Literal["detection", "classification"]


def pil_to_chw_float32(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to CHW float32 in [0, 1]."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = array[:, :, None]
    return np.transpose(array, (2, 0, 1))


class MultiModalManifestDataset(TorchDataset):  # type: ignore[misc]
    """Read images and metadata from scene/split/incremental manifest CSV files.

    Images are returned as RGB PIL images by default. Pass ``transform`` to
    convert to tensors, normalize, or apply model-specific preprocessing.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        mode: Mode = "detection",
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        scene_to_index: dict[str, int] | None = None,
    ) -> None:
        if mode not in {"detection", "classification"}:
            raise ValueError("mode must be 'detection' or 'classification'")
        self.manifest_path = Path(manifest_path)
        self.mode = mode
        self.transform = transform
        self.target_transform = target_transform
        self.scene_to_index = scene_to_index or {"air": 0, "sea": 1, "urban": 2, "forest": 3}
        with self.manifest_path.open(newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        image_path = resolve_manifest_path(row["image_path"], self.manifest_path)
        with Image.open(image_path) as image:
            image_data = image.convert("RGB")
            if self.transform is not None:
                image_value = self.transform(image_data)
            else:
                image_value = image_data.copy()

        sample = {
            "image": image_value,
            "image_path": str(image_path),
            "sensor_type": row.get("sensor_type", ""),
            "scene_label": row.get("scene_label", ""),
            "split": row.get("split", ""),
        }
        if self.mode == "detection":
            labels = self._read_detection_labels(row)
            sample["labels"] = self.target_transform(labels) if self.target_transform else labels
        else:
            target = self.scene_to_index.get(row.get("scene_label", ""), -1)
            sample["target"] = self.target_transform(target) if self.target_transform else target
        return sample

    def _read_detection_labels(self, row: dict[str, str]) -> np.ndarray:
        label_path = resolve_manifest_path(row.get("label_path", ""), self.manifest_path)
        if not label_path.is_file():
            return np.zeros((0, 5), dtype=np.float32)
        values: list[list[float]] = []
        for line in label_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                continue
            values.append([float(fields[0]), *[float(value) for value in fields[1:]]])
        if not values:
            return np.zeros((0, 5), dtype=np.float32)
        return np.asarray(values, dtype=np.float32)
