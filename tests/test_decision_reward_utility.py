from __future__ import annotations

import math

import pytest

from decision.reward_utility import DetectionBox, frame_f1_at_iou50


def box(label: int, score: float, coordinates: tuple[float, float, float, float]) -> DetectionBox:
    return DetectionBox(label=label, score=score, box=coordinates)


def test_frame_f1_is_one_for_a_perfect_class_aware_match() -> None:
    prediction = box(2, 0.95, (10.0, 10.0, 20.0, 20.0))
    target = box(2, 1.0, (10.0, 10.0, 20.0, 20.0))

    assert frame_f1_at_iou50([prediction], [target]) == 1.0


def test_frame_f1_penalizes_wrong_class_and_duplicate_predictions() -> None:
    target = box(1, 1.0, (0.0, 0.0, 10.0, 10.0))
    matching = box(1, 0.95, (0.0, 0.0, 10.0, 10.0))
    duplicate = box(1, 0.80, (0.0, 0.0, 10.0, 10.0))
    wrong_class = box(2, 0.90, (0.0, 0.0, 10.0, 10.0))

    assert frame_f1_at_iou50([matching, duplicate, wrong_class], [target]) == 0.5


def test_frame_f1_is_zero_without_any_overlap() -> None:
    prediction = box(0, 0.90, (20.0, 20.0, 30.0, 30.0))
    target = box(0, 1.0, (0.0, 0.0, 10.0, 10.0))

    assert frame_f1_at_iou50([prediction], [target]) == 0.0


def test_frame_f1_handles_empty_collections() -> None:
    target = box(0, 1.0, (0.0, 0.0, 10.0, 10.0))
    prediction = box(0, 0.90, (0.0, 0.0, 10.0, 10.0))

    assert frame_f1_at_iou50([], []) == 1.0
    assert frame_f1_at_iou50([prediction], []) == 0.0
    assert frame_f1_at_iou50([], [target]) == 0.0


@pytest.mark.parametrize(
    ("label", "score", "coordinates"),
    [
        (-1, 0.5, (0.0, 0.0, 1.0, 1.0)),
        (0, math.nan, (0.0, 0.0, 1.0, 1.0)),
        (0, math.inf, (0.0, 0.0, 1.0, 1.0)),
        (0, -0.1, (0.0, 0.0, 1.0, 1.0)),
        (0, 1.1, (0.0, 0.0, 1.0, 1.0)),
        (0, 0.5, (0.0, 0.0, 0.0, 1.0)),
        (0, 0.5, (0.0, 0.0, 1.0, math.inf)),
    ],
)
def test_detection_box_rejects_invalid_label_score_or_coordinates(
    label: int,
    score: float,
    coordinates: tuple[float, float, float, float],
) -> None:
    with pytest.raises(ValueError):
        box(label, score, coordinates)


def test_detection_box_rejects_finite_coordinates_with_overflowing_area() -> None:
    with pytest.raises(ValueError):
        box(0, 0.5, (0.0, 0.0, 1e308, 1e308))


def test_frame_f1_handles_large_finite_area_boxes() -> None:
    large_box = box(0, 0.90, (0.0, 0.0, 1e154, 1e154))

    assert frame_f1_at_iou50([large_box], [large_box]) == 1.0


def test_equal_score_predictions_use_input_order_deterministically() -> None:
    target_a = box(0, 1.0, (0.0, 0.0, 10.0, 10.0))
    target_b = box(0, 1.0, (10.0, 0.0, 20.0, 10.0))
    overlaps_both = box(0, 0.90, (0.0, 0.0, 20.0, 10.0))
    overlaps_a_only = box(0, 0.90, (0.0, 0.0, 10.0, 10.0))

    assert frame_f1_at_iou50([overlaps_both, overlaps_a_only], [target_a, target_b]) == 0.5
    assert frame_f1_at_iou50([overlaps_a_only, overlaps_both], [target_a, target_b]) == 1.0


def test_frame_f1_selects_highest_iou_target_independent_of_target_order() -> None:
    target_a = box(0, 1.0, (0.0, 0.0, 10.0, 10.0))
    target_b = box(0, 1.0, (5.0, 0.0, 15.0, 10.0))
    overlaps_b_more = box(0, 0.95, (2.0, 0.0, 14.0, 10.0))
    overlaps_a_only = box(0, 0.90, (0.0, 0.0, 10.0, 10.0))

    predictions = [overlaps_b_more, overlaps_a_only]

    assert frame_f1_at_iou50(predictions, [target_a, target_b]) == 1.0
    assert frame_f1_at_iou50(predictions, [target_b, target_a]) == 1.0


def test_frame_f1_uses_canonical_target_order_for_equal_iou_matches() -> None:
    target_a = box(0, 1.0, (0.0, 0.0, 10.0, 10.0))
    target_b = box(0, 1.0, (10.0, 0.0, 20.0, 10.0))
    overlaps_both = box(0, 0.95, (0.0, 0.0, 20.0, 10.0))
    overlaps_b_only = box(0, 0.90, (10.0, 0.0, 20.0, 10.0))

    predictions = [overlaps_both, overlaps_b_only]

    assert frame_f1_at_iou50(predictions, [target_a, target_b]) == 1.0
    assert frame_f1_at_iou50(predictions, [target_b, target_a]) == 1.0
