from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_compare_tensor_records_a_finite_exact_shape_pass() -> None:
    from deployment.ascend.parity import compare_tensor

    expected = np.asarray([[1.0, 2.0]], dtype=np.float32)
    actual = expected + np.asarray([[1e-6, -1e-6]], dtype=np.float32)

    result = compare_tensor(expected, actual, atol=1e-5, rtol=1e-3)

    assert result["status"] == "pass"
    assert result["max_abs_error"] > 0.0


def test_compare_tensor_rejects_wrong_shape_and_nonfinite_values() -> None:
    from deployment.ascend.parity import compare_tensor

    expected = np.zeros((1, 2), dtype=np.float32)
    assert compare_tensor(expected, np.zeros((2,), dtype=np.float32))["status"] == "fail"
    assert compare_tensor(expected, np.asarray([[0.0, np.nan]], dtype=np.float32))["status"] == "fail"


def test_model_parity_runs_a_static_om_session_and_writes_evidence(tmp_path: Path) -> None:
    from deployment.ascend.parity import check_model_parity

    om_path = tmp_path / "model.om"
    input_path = tmp_path / "input.npy"
    expected_path = tmp_path / "expected.npy"
    report_path = tmp_path / "parity.json"
    actual_path = tmp_path / "actual.npy"
    om_path.write_bytes(b"om")
    np.save(input_path, np.zeros((1, 3, 2, 2), dtype=np.float32))
    np.save(expected_path, np.asarray([[1.0, 2.0]], dtype=np.float32))

    class FakeSession:
        def __init__(self, path: Path, *, device_id: int) -> None:
            assert path == om_path
            assert device_id == 0

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
            assert value.shape == (1, 3, 2, 2)
            return (np.asarray([[1.0, 2.0]], dtype=np.float32),)

    report = check_model_parity(
        model_path=om_path,
        input_path=input_path,
        expected_path=expected_path,
        output_path=report_path,
        actual_output_path=actual_path,
        session_factory=FakeSession,
    )

    assert report["status"] == "pass"
    assert report_path.is_file()
    np.testing.assert_array_equal(np.load(actual_path, allow_pickle=False), np.asarray([[1.0, 2.0]], dtype=np.float32))


def test_model_parity_refuses_multiple_or_missing_outputs(tmp_path: Path) -> None:
    from deployment.ascend.parity import check_model_parity

    om_path = tmp_path / "model.om"
    input_path = tmp_path / "input.npy"
    expected_path = tmp_path / "expected.npy"
    om_path.write_bytes(b"om")
    np.save(input_path, np.zeros((1, 1), dtype=np.float32))
    np.save(expected_path, np.zeros((1, 1), dtype=np.float32))

    class FakeSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, _value: np.ndarray) -> tuple[np.ndarray, ...]:
            return (np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float32))

    with pytest.raises(ValueError, match="exactly one output"):
        check_model_parity(
            model_path=om_path,
            input_path=input_path,
            expected_path=expected_path,
            output_path=tmp_path / "report.json",
            session_factory=FakeSession,
        )


def test_parity_cli_returns_zero_for_a_passed_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.check_ascend_parity import main

    report_path = tmp_path / "report.json"

    def fake_check(**_kwargs: object) -> dict[str, str]:
        return {"status": "pass"}

    monkeypatch.setattr("tools.check_ascend_parity.check_model_parity", fake_check)

    assert main(
        [
            "--model",
            str(tmp_path / "model.om"),
            "--input",
            str(tmp_path / "input.npy"),
            "--expected",
            str(tmp_path / "expected.npy"),
            "--output",
            str(report_path),
        ]
    ) == 0


def test_yolo_semantic_parity_accepts_same_classes_scores_and_nearby_boxes() -> None:
    from deployment.ascend.parity import compare_yolo_detection_semantics

    expected = np.zeros((1, 8, 2), dtype=np.float32)
    expected[0, :4, 0] = (320.0, 320.0, 128.0, 128.0)
    expected[0, :4, 1] = (120.0, 164.0, 80.0, 80.0)
    expected[0, 5, 0] = 0.90
    expected[0, 6, 1] = 0.75
    actual = expected.copy()
    actual[0, 0, 0] += 0.2
    actual[0, 5, 0] -= 0.001

    result = compare_yolo_detection_semantics(expected, actual, input_size=(640, 512))

    assert result["status"] == "pass"
    assert result["expected_count"] == result["actual_count"] == 2
    assert result["min_iou"] > 0.95


def test_yolo_semantic_parity_rejects_changed_class_or_missing_box() -> None:
    from deployment.ascend.parity import compare_yolo_detection_semantics

    expected = np.zeros((1, 8, 1), dtype=np.float32)
    expected[0, :4, 0] = (320.0, 320.0, 128.0, 128.0)
    expected[0, 5, 0] = 0.90
    actual = expected.copy()
    actual[0, 5, 0] = 0.0
    actual[0, 6, 0] = 0.90

    result = compare_yolo_detection_semantics(expected, actual, input_size=(640, 512))

    assert result["status"] == "fail"


def test_yolo_semantic_parity_accepts_bounded_fp16_coordinate_drift_for_small_box() -> None:
    from deployment.ascend.parity import compare_yolo_detection_semantics

    expected = np.zeros((1, 8, 1), dtype=np.float32)
    expected[0, :4, 0] = (320.0, 320.0, 8.0, 8.0)
    expected[0, 5, 0] = 0.90
    actual = expected.copy()
    actual[0, 0, 0] += 0.24

    result = compare_yolo_detection_semantics(expected, actual, input_size=(640, 512))

    assert result["min_iou"] < 0.95
    assert result["status"] == "pass"
    assert result["matches"][0]["max_coordinate_delta_px"] <= 0.25
    assert result["matches"][0]["accepted_by"] == "coordinate_tolerance"


def test_yolo_semantic_parity_rejects_coordinate_drift_above_fp16_tolerance() -> None:
    from deployment.ascend.parity import compare_yolo_detection_semantics

    expected = np.zeros((1, 8, 1), dtype=np.float32)
    expected[0, :4, 0] = (320.0, 320.0, 8.0, 8.0)
    expected[0, 5, 0] = 0.90
    actual = expected.copy()
    actual[0, 0, 0] += 0.26

    result = compare_yolo_detection_semantics(expected, actual, input_size=(640, 512))

    assert result["min_iou"] < 0.95
    assert result["status"] == "fail"


def test_yolo_semantic_parity_writes_a_json_report_and_cli_returns_its_status(tmp_path: Path) -> None:
    from deployment.ascend.parity import check_yolo_semantic_parity
    from tools.check_ascend_parity import main

    expected_path = tmp_path / "expected.npy"
    actual_path = tmp_path / "actual.npy"
    report_path = tmp_path / "semantic.json"
    value = np.zeros((1, 8, 1), dtype=np.float32)
    value[0, :4, 0] = (320.0, 320.0, 128.0, 128.0)
    value[0, 5, 0] = 0.90
    np.save(expected_path, value)
    np.save(actual_path, value)

    report = check_yolo_semantic_parity(
        expected_path=expected_path,
        actual_path=actual_path,
        output_path=report_path,
        input_size=(640, 512),
    )

    assert report["status"] == "pass"
    assert report_path.is_file()
    assert main(
        [
            "--mode",
            "yolo-semantic",
            "--expected",
            str(expected_path),
            "--actual",
            str(actual_path),
            "--output",
            str(tmp_path / "semantic-cli.json"),
        ]
    ) == 0


def test_yolo_semantic_parity_cli_forwards_six_candidate_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.check_ascend_parity import main

    calls: list[dict[str, object]] = []

    def fake_check(**kwargs: object) -> dict[str, str]:
        calls.append(kwargs)
        return {"status": "pass"}

    monkeypatch.setattr("tools.check_ascend_parity.check_yolo_semantic_parity", fake_check)
    assert main(
        [
            "--mode", "yolo-semantic",
            "--expected", str(tmp_path / "expected.npy"),
            "--actual", str(tmp_path / "actual.npy"),
            "--output", str(tmp_path / "semantic.json"),
            "--class-count", "6",
        ]
    ) == 0
    assert calls == [{
        "expected_path": str(tmp_path / "expected.npy"),
        "actual_path": str(tmp_path / "actual.npy"),
        "output_path": str(tmp_path / "semantic.json"),
        "input_size": (640, 512),
        "conf_threshold": 0.25,
        "nms_threshold": 0.45,
        "class_count": 6,
        "min_iou": 0.95,
        "max_score_delta": 0.01,
        "max_coordinate_delta_px": 0.25,
    }]
