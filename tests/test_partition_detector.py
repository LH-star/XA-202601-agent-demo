from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common.contracts import DetectionRequest, DetectionResult, FrameMeta, ImageInput, SceneLabel, SensorType, Split
from common.errors import RecoverableModelError


def _item(tmp_path: Path) -> ImageInput:
    return ImageInput(
        FrameMeta("frame", tmp_path / "frame.png", None, SensorType.IR, SceneLabel.UNKNOWN, Split.TEST, 640, 512, None, "raw"),
        np.zeros((512, 640), dtype=np.uint8),
    )


class _Detector:
    detector_id = "child"

    def __init__(self, result: DetectionResult | None = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.close_calls = 0

    def detect(self, _item: ImageInput, _request: DetectionRequest) -> DetectionResult:
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result

    def close(self) -> None:
        self.close_calls += 1


def _result(frame: str, trace: str, labels: tuple[int, ...], scores: tuple[float, ...], version: str) -> DetectionResult:
    return DetectionResult(
        frame,
        trace,
        tuple((float(index * 20), 0.0, float(index * 20 + 10), 10.0) for index in range(len(labels))),
        scores,
        labels,
        "xyxy_pixels",
        version,
        2.0,
    )


def test_partition_detector_filters_partitions_and_orders_results(tmp_path: Path) -> None:
    from deployment.ascend.partition_detector import ClassPartitionDetector

    old = _Detector(_result("frame", "trace", (3, 0, 5), (0.8, 0.9, 0.7), "old@1"))
    new = _Detector(_result("frame", "trace", (4, 2, 5), (0.6, 0.95, 0.85), "new@1"))
    detector = ClassPartitionDetector(old, new, nms_threshold=0.45)

    result = detector.detect(_item(tmp_path), DetectionRequest("frame", "trace", (640, 512), 0.25, 0.45))

    assert result.labels == (0, 5, 3, 4)
    assert result.scores == pytest.approx((0.9, 0.85, 0.8, 0.6))
    assert result.model_version == "class_partition_v1:old@1+new@1"
    assert "class_partition_fusion" in result.warnings
    assert "partition_out_of_range" in result.warnings


def test_partition_detector_rejects_identity_mismatch_and_propagates_child_failure(tmp_path: Path) -> None:
    from deployment.ascend.partition_detector import ClassPartitionDetector

    request = DetectionRequest("frame", "trace", (640, 512), 0.25, 0.45)
    old = _Detector(_result("wrong", "trace", (0,), (0.9,), "old@1"))
    new = _Detector(_result("frame", "trace", (4,), (0.8,), "new@1"))
    detector = ClassPartitionDetector(old, new, nms_threshold=0.45)

    with pytest.raises(RecoverableModelError, match="frame_id"):
        detector.detect(_item(tmp_path), request)

    failed = ClassPartitionDetector(
        _Detector(error=RecoverableModelError("child failed")),
        new,
        nms_threshold=0.45,
    )
    with pytest.raises(RecoverableModelError, match="child failed"):
        failed.detect(_item(tmp_path), request)


def test_partition_detector_close_is_idempotent(tmp_path: Path) -> None:
    from deployment.ascend.partition_detector import ClassPartitionDetector

    old = _Detector(_result("frame", "trace", (), (), "old@1"))
    new = _Detector(_result("frame", "trace", (), (), "new@1"))
    detector = ClassPartitionDetector(old, new, nms_threshold=0.45)
    detector.close()
    detector.close()

    assert old.close_calls == 1
    assert new.close_calls == 1
