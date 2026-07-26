"""Smoke tests for IncrementalBuffer — metadata-only online candidate selector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common.contracts import (
    DetectionResult,
    FrameMeta,
    ImageInput,
    SceneLabel,
    SensorType,
    Split,
)
from incremental.buffer import IncrementalBuffer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_item(frame_id: str = "ir_air_000001") -> ImageInput:
    return ImageInput(
        meta=FrameMeta(
            frame_id=frame_id,
            image_path=Path("sample.png"),
            label_path=None,
            sensor_type=SensorType.IR,
            scene_label=SceneLabel.AIR,
            split=Split.TEST,
            width=640,
            height=512,
            sha256=None,
            process_version="raw",
        ),
        image=np.zeros((512, 640), dtype=np.uint8),
    )


def _make_detections(
    frame_id: str = "ir_air_000001",
    scores: tuple[float, ...] = (),
) -> DetectionResult:
    return DetectionResult(
        frame_id=frame_id,
        trace_id="trace-1",
        boxes=tuple((0, 0, 10, 10) for _ in scores),
        scores=scores,
        labels=tuple(0 for _ in scores),
        coordinate_format="xyxy_pixels",
        model_version="det-ir-v1",
        inference_time_ms=10.0,
    )


# ---------------------------------------------------------------------------
# Structured selection result
# ---------------------------------------------------------------------------


class TestSelectionResult:
    def test_empty_scores_triggers_selection(self):
        buffer = IncrementalBuffer(uncertainty_threshold=0.5)
        item = _make_item()
        detections = _make_detections(scores=())

        result = buffer.select(item, detections, stage="base_test")

        assert result.selected is True
        assert result.reason == "low_confidence"
        assert 0.0 <= result.uncertainty_score <= 1.0
        assert result.selector_version == "incremental_buffer_v1"
        assert "incremental_selection_only" in result.warnings

    def test_low_confidence_triggers_selection(self):
        buffer = IncrementalBuffer(uncertainty_threshold=0.5)
        item = _make_item()
        detections = _make_detections(scores=(0.3,))

        result = buffer.select(item, detections, stage="base_test")

        assert result.selected is True
        assert result.reason == "low_confidence"

    def test_high_confidence_not_selected(self):
        buffer = IncrementalBuffer(uncertainty_threshold=0.3)
        item = _make_item()
        detections = _make_detections(scores=(0.9,))

        result = buffer.select(item, detections, stage="base_test")

        assert result.selected is False
        assert result.reason == "not_selected"

    def test_threshold_boundary(self):
        """Score exactly at threshold is NOT selected (< not <=)."""
        buffer = IncrementalBuffer(uncertainty_threshold=0.5)
        item = _make_item()
        detections = _make_detections(scores=(0.5,))

        result = buffer.select(item, detections, stage="base_test")

        assert result.selected is False


# ---------------------------------------------------------------------------
# Candidate tracking
# ---------------------------------------------------------------------------


class TestCandidateTracking:
    def test_selected_candidate_is_recorded(self):
        buffer = IncrementalBuffer()
        item = _make_item("f1")
        detections = _make_detections("f1", scores=())

        buffer.select(item, detections, stage="base_test")

        assert buffer.size == 1
        assert buffer.items[0].frame_id == "f1"
        assert buffer.items[0].stage == "base_test"
        assert buffer.items[0].reason == "low_confidence"

    def test_not_selected_is_not_recorded(self):
        buffer = IncrementalBuffer(uncertainty_threshold=0.3)
        item = _make_item("f2")
        detections = _make_detections("f2", scores=(0.9,))

        buffer.select(item, detections, stage="base_test")

        assert buffer.size == 0

    def test_multiple_candidates_accumulate(self):
        buffer = IncrementalBuffer()
        for i, fid in enumerate(["a", "b", "c"]):
            item = _make_item(fid)
            detections = _make_detections(fid, scores=())
            buffer.select(item, detections, stage="base_train")

        assert buffer.size == 3
        assert [r.frame_id for r in buffer.items] == ["a", "b", "c"]

    def test_stage_is_tracked_per_candidate(self):
        buffer = IncrementalBuffer()
        for fid, stage in [("a", "base_train"), ("b", "base_val"), ("c", "base_test")]:
            item = _make_item(fid)
            detections = _make_detections(fid, scores=())
            buffer.select(item, detections, stage=stage)

        assert {r.stage for r in buffer.items} == {"base_train", "base_val", "base_test"}


# ---------------------------------------------------------------------------
# Reproducibility and metadata
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_defaults_are_identical(self):
        b1 = IncrementalBuffer()
        b2 = IncrementalBuffer()

        assert b1.seed == b2.seed == 42
        assert b1.data_version == b2.data_version == "base_split_v1"
        assert b1.uncertainty_threshold == b2.uncertainty_threshold == 0.35

    def test_custom_seed_and_version(self):
        buffer = IncrementalBuffer(seed=123, data_version="test_v1")

        assert buffer.seed == 123
        assert buffer.data_version == "test_v1"

    def test_snapshot_includes_metadata(self):
        buffer = IncrementalBuffer(seed=123, data_version="test_v1")
        item = _make_item("f1")
        detections = _make_detections("f1", scores=())
        buffer.select(item, detections, stage="base_test")

        snap = buffer.snapshot()

        assert snap["data_version"] == "test_v1"
        assert snap["seed"] == 123
        assert snap["uncertainty_threshold"] == 0.35
        assert snap["candidate_count"] == 1
        assert snap["candidate_frame_ids"] == ["f1"]
        assert snap["stages_seen"] == ["base_test"]

    def test_snapshot_when_empty(self):
        buffer = IncrementalBuffer()
        snap = buffer.snapshot()

        assert snap["candidate_count"] == 0
        assert snap["candidate_frame_ids"] == []
        assert snap["stages_seen"] == []


# ---------------------------------------------------------------------------
# Protocol compatibility
# ---------------------------------------------------------------------------


class TestProtocolCompatibility:
    def test_satisfies_incremental_selector_protocol(self):
        from common.interfaces import IncrementalSelector

        buffer = IncrementalBuffer()
        assert isinstance(buffer, IncrementalSelector)

    def test_select_without_stage_uses_default(self):
        """stage parameter is optional — protocol stays backward-compatible."""
        buffer = IncrementalBuffer()
        item = _make_item()
        detections = _make_detections(scores=())

        # works without explicit stage
        result = buffer.select(item, detections)
        assert result.selected is True
