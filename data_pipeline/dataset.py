"""Reusable Dataset templates for detection and scene classification."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from PIL import Image

from common.errors import InputError
from data_pipeline.manifest_paths import resolve_manifest_path
from data_pipeline.yolo_labels import parse_yolo_label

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
        classification_target_column: str = "scene_label",
        class_to_index: dict[str, int] | None = None,
    ) -> None:
        if mode not in {"detection", "classification"}:
            raise ValueError("mode must be 'detection' or 'classification'")
        self.manifest_path = Path(manifest_path)
        self.mode = mode
        self.transform = transform
        self.target_transform = target_transform
        if not isinstance(classification_target_column, str) or not classification_target_column.strip():
            raise ValueError("classification_target_column must be a non-empty string")
        if scene_to_index is not None and class_to_index is not None:
            raise ValueError("provide scene_to_index or class_to_index, not both")
        self.classification_target_column = classification_target_column.strip()
        self.class_to_index = dict(
            class_to_index or scene_to_index or {"air": 0, "sea": 1, "urban": 2, "forest": 3}
        )
        self.scene_to_index = self.class_to_index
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
            scene_label = row.get(self.classification_target_column, "")
            try:
                target = self.class_to_index[scene_label]
            except KeyError as exc:
                raise InputError(
                    f"unknown {self.classification_target_column} {scene_label!r} in {self.manifest_path}"
                ) from exc
            sample["target"] = self.target_transform(target) if self.target_transform else target
        return sample

    def _read_detection_labels(self, row: dict[str, str]) -> np.ndarray:
        label_path = resolve_manifest_path(row.get("label_path", ""), self.manifest_path)
        boxes = parse_yolo_label(label_path)
        if not boxes:
            return np.zeros((0, 5), dtype=np.float32)
        return np.asarray([box.as_row() for box in boxes], dtype=np.float32)
