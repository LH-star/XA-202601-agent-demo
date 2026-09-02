"""Ascend OM adapter that reuses the frozen YOLO host postprocessing path."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from common.contracts import DetectionRequest, DetectionResult, ImageInput
from common.errors import BackendUnavailable
from deployment.ascend.runtime import AscendModelSession, AscendRuntime
from detection.onnx_backend import OnnxYoloDetector


class AscendYoloDetector:
    """Run a static YOLO OM through ACL and decode it with the shared host code."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str,
        detector_id: str,
        model_input_size: int = 640,
        class_count: int = 4,
        device_id: int = 0,
        runtime: AscendRuntime | None = None,
        session_factory: Callable[..., Any] = AscendModelSession,
    ) -> None:
        self.model_path = Path(model_path)
        self._session: Any | None = None
        self._closed = False
        if not self.model_path.is_file():
            raise BackendUnavailable(f"Ascend OM model does not exist: {self.model_path}")
        try:
            kwargs: dict[str, Any] = {"device_id": device_id}
            if runtime is not None:
                kwargs["runtime"] = runtime
            self._session = session_factory(self.model_path, **kwargs)
            self._decoder = OnnxYoloDetector(
                self.model_path,
                model_version=model_version,
                detector_id=detector_id,
                model_input_size=model_input_size,
                class_count=class_count,
                backend=self._session,
            )
        except Exception as exc:
            self.close()
            if isinstance(exc, BackendUnavailable):
                raise
            raise BackendUnavailable(f"unable to initialize Ascend YOLO detector: {exc}") from exc

    def detect(self, item: ImageInput, request: DetectionRequest) -> DetectionResult:
        if self._closed:
            raise BackendUnavailable("Ascend YOLO detector is closed")
        return self._decoder.detect(item, request)

    def close(self) -> None:
        """Release the ACL model/session once, including partial construction failure."""

        if self._closed:
            return
        self._closed = True
        session, self._session = self._session, None
        if session is not None and hasattr(session, "close"):
            try:
                session.close()
            except Exception:
                pass
