"""Reference online preprocessing for the Contracts v1 pipeline."""

from __future__ import annotations

import numpy as np
from PIL import Image

from common.contracts import ImageInput
from common.errors import ContractError
from data_pipeline.image_processing import PROCESS_MODES, process_image


class IdentityPreprocessor:
    """Accept the raw reference path without mutating FrameMeta."""

    supported_ops = {"raw"}

    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        if not all(operation in self.supported_ops for operation in ops):
            raise ContractError("reference preprocessor only supports raw")
        return item


class SensorAwarePreprocessor:
    """Apply a declared per-sensor image transform without changing FrameMeta."""

    supported_ops = {"raw"}

    def __init__(self, *, ir_mode: str = "raw", sar_mode: str = "raw") -> None:
        if ir_mode not in PROCESS_MODES or sar_mode not in PROCESS_MODES:
            raise ContractError("sensor preprocessing mode is unsupported")
        self.ir_mode = ir_mode
        self.sar_mode = sar_mode

    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        if not all(operation in self.supported_ops for operation in ops):
            raise ContractError("sensor-aware preprocessor only supports raw strategy operations")
        mode = self.ir_mode if item.meta.sensor_type.value == "IR" else self.sar_mode if item.meta.sensor_type.value == "SAR" else "raw"
        if mode == "raw":
            return item
        try:
            processed = process_image(Image.fromarray(item.image), mode, sensor=item.meta.sensor_type.value)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"unable to apply {mode} preprocessing") from exc
        array = np.asarray(processed)
        if array.shape != item.image.shape:
            raise ContractError("sensor preprocessing must preserve image dimensions")
        return ImageInput(item.meta, np.array(array, copy=True))
