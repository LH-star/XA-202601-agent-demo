"""Explicit detector registry used by the V1 integration pipeline."""

from __future__ import annotations

from collections.abc import Mapping

from common.errors import BackendUnavailable
from common.interfaces import Detector


class StaticDetectorRouter:
    """Resolve exact detector IDs and never silently substitute another one."""

    def __init__(self, detectors: Mapping[str, Detector]) -> None:
        self._detectors = dict(detectors)
        if not self._detectors:
            raise ValueError("detectors must not be empty")

    def resolve(self, detector_id: str) -> Detector:
        try:
            return self._detectors[detector_id]
        except KeyError as exc:
            raise BackendUnavailable(f"detector is unavailable: {detector_id}") from exc
