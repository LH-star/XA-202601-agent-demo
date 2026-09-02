"""Lazy detector wrapper that loads an OM only after routing selects it."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from common.contracts import DetectionRequest, DetectionResult, ImageInput
from common.errors import BackendUnavailable


class LazyAscendYoloDetector:
    """Preserve the Detector interface while keeping unselected OMs unloaded."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str,
        detector_id: str,
        model_input_size: int = 640,
        class_count: int = 4,
        device_id: int = 0,
        runtime: object | None = None,
        detector_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_version = model_version
        self.detector_id = detector_id
        self.model_input_size = model_input_size
        self.class_count = class_count
        self.device_id = device_id
        self.runtime = runtime
        self._detector_factory = detector_factory
        self._detector: Any | None = None
        self._closed = False
        if not self.model_path.is_file():
            raise BackendUnavailable(f"Ascend OM model does not exist: {self.model_path}")

    def _get_detector(self) -> Any:
        if self._closed:
            raise BackendUnavailable("Ascend detector is closed")
        if self._detector is None:
            factory = self._detector_factory
            if factory is None:
                from deployment.ascend.detector_adapter import AscendYoloDetector

                factory = AscendYoloDetector
            kwargs: dict[str, Any] = {
                "model_version": self.model_version,
                "detector_id": self.detector_id,
                "model_input_size": self.model_input_size,
                "class_count": self.class_count,
                "device_id": self.device_id,
            }
            if self.runtime is not None:
                kwargs["runtime"] = self.runtime
            self._detector = factory(
                self.model_path,
                **kwargs,
            )
        return self._detector

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        return self._get_detector().detect(item, request)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        detector, self._detector = self._detector, None
        if detector is not None and hasattr(detector, "close"):
            detector.close()
