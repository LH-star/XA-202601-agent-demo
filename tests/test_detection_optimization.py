"""Tests for the frozen detector optimization candidate matrix."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import math
from pathlib import Path

import pytest
import yaml

import detection.optimization as optimization
from detection.experiment import load_experiment_config
from detection.optimization import (
    DetectionOptimizationError,
    build_candidate_config,
    load_optimization_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
REAL_MATRIX = ROOT / "detection" / "configs" / "detection_optimization_v1.yaml"
EXPECTED_IDS = (
    "det_ir_raw_e50_candidate",
    "det_ir_raw_e100_candidate",
    "det_sar_raw_e50_candidate",
    "det_sar_denoise_light_e50_candidate",
)


def _matrix_data() -> dict[str, object]:
    return {
        "version": "detection_optimization_v1",
        "seed": 20260705,
        "selection_split": "val",
        "minimum_map50_gain": 0.005,
        "execution": {"device": "0", "batch": 8, "workers": 4},
        "formal_configs": {
            "IR": "detection/configs/det_ir_v1.yaml",
            "SAR": "detection/configs/det_sar_v1.yaml",
        },
        "candidates": [
            {
                "candidate_id": "det_ir_raw_e50_candidate",
                "sensor_type": "IR",
                "process_version": "raw",
                "data_yaml": "artifacts/yolo_dataset/views/ir/dataset.yaml",
                "epochs": 50,
                "run_name": "det_ir_raw_e50_candidate",
                "output_root": (
                    "artifacts/models/detection_candidates/"
                    "det_ir_raw_e50_candidate"
                ),
            },
            {
                "candidate_id": "det_ir_raw_e100_candidate",
                "sensor_type": "IR",
                "process_version": "raw",
                "data_yaml": "artifacts/yolo_dataset/views/ir/dataset.yaml",
                "epochs": 100,
                "run_name": "det_ir_raw_e100_candidate",
                "output_root": (
                    "artifacts/models/detection_candidates/"
                    "det_ir_raw_e100_candidate"
                ),
            },
            {
                "candidate_id": "det_sar_raw_e50_candidate",
                "sensor_type": "SAR",
                "process_version": "raw",
                "data_yaml": "artifacts/yolo_dataset/views/sar/dataset.yaml",
                "epochs": 50,
                "run_name": "det_sar_raw_e50_candidate",
                "output_root": (
                    "artifacts/models/detection_candidates/"
                    "det_sar_raw_e50_candidate"
                ),
            },
            {
                "candidate_id": "det_sar_denoise_light_e50_candidate",
                "sensor_type": "SAR",
                "process_version": "denoise_light",
                "data_yaml": (
                    "artifacts/yolo_dataset_denoise_light/views/sar/dataset.yaml"
                ),
                "epochs": 50,
                "run_name": "det_sar_denoise_light_e50_candidate",
                "output_root": (
                    "artifacts/models/detection_candidates/"
                    "det_sar_denoise_light_e50_candidate"
                ),
            },
        ],
    }


def _write_matrix(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_loads_real_matrix_with_exact_order_defaults_and_rooted_paths() -> None:
    matrix = load_optimization_matrix(REAL_MATRIX)

    assert matrix.source_path == REAL_MATRIX.resolve()
    assert matrix.version == "detection_optimization_v1"
    assert matrix.seed == 20260705
    assert matrix.selection_split == "val"
    assert matrix.minimum_map50_gain == pytest.approx(0.005)
    assert (matrix.device, matrix.batch, matrix.workers) == ("0", 8, 4)
    assert tuple(matrix.formal_configs) == ("IR", "SAR")
    assert matrix.formal_configs == {
        "IR": (ROOT / "detection/configs/det_ir_v1.yaml").resolve(),
        "SAR": (ROOT / "detection/configs/det_sar_v1.yaml").resolve(),
    }
    assert tuple(candidate.candidate_id for candidate in matrix.candidates) == EXPECTED_IDS
    assert tuple(
        candidate.data_yaml.relative_to(ROOT).as_posix()
        for candidate in matrix.candidates
    ) == (
        "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "artifacts/yolo_dataset/views/sar/dataset.yaml",
        "artifacts/yolo_dataset_denoise_light/views/sar/dataset.yaml",
    )
    assert all(candidate.data_yaml.is_absolute() for candidate in matrix.candidates)
    assert all(candidate.output_root.is_absolute() for candidate in matrix.candidates)


def test_builds_ir_candidate_with_candidate_owned_fields() -> None:
    matrix = load_optimization_matrix(REAL_MATRIX)

    candidate = build_candidate_config(matrix, "det_ir_raw_e100_candidate")

    assert candidate.sensor_type == "IR"
    assert candidate.detector_id == "det_ir"
    assert candidate.epochs == 100
    assert candidate.device == "0"
    assert candidate.batch == 8
    assert candidate.workers == 4
    assert candidate.data_path == ROOT / "artifacts/yolo_dataset/views/ir/dataset.yaml"
    assert candidate.run_name == "det_ir_raw_e100_candidate"
    assert candidate.output_root == (
        ROOT / "artifacts/models/detection_candidates/det_ir_raw_e100_candidate"
    )
    assert candidate.source_path == matrix.source_path


def test_candidate_preserves_every_non_candidate_formal_field() -> None:
    matrix = load_optimization_matrix(REAL_MATRIX)
    formal = load_experiment_config(matrix.formal_configs["SAR"])

    candidate = build_candidate_config(matrix, "det_sar_denoise_light_e50_candidate")

    candidate_owned = {
        "source_path",
        "process_version",
        "data_path",
        "epochs",
        "run_name",
        "output_root",
        "device",
        "batch",
        "workers",
    }
    for field in fields(formal):
        if field.name not in candidate_owned:
            assert getattr(candidate, field.name) == getattr(formal, field.name), field.name


def test_candidate_construction_does_not_mutate_formal_object_or_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = load_optimization_matrix(REAL_MATRIX)
    formal_path = matrix.formal_configs["IR"]
    original_bytes = formal_path.read_bytes()
    formal = load_experiment_config(formal_path)
    original_object = deepcopy(formal)
    monkeypatch.setattr(optimization, "load_experiment_config", lambda _path: formal)

    candidate = build_candidate_config(matrix, "det_ir_raw_e50_candidate")

    assert candidate is not formal
    assert formal == original_object
    assert formal_path.read_bytes() == original_bytes


def test_unknown_candidate_has_stable_error() -> None:
    matrix = load_optimization_matrix(REAL_MATRIX)

    with pytest.raises(
        DetectionOptimizationError,
        match=r"^unknown candidate_id: missing$",
    ):
        build_candidate_config(matrix, "missing")


def test_candidate_build_rejects_mutated_formal_config_mapping_before_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = load_optimization_matrix(REAL_MATRIX)
    matrix.formal_configs["IR"] = matrix.formal_configs["SAR"]
    monkeypatch.setattr(
        optimization,
        "load_experiment_config",
        lambda _path: pytest.fail("mutated formal config must not load"),
    )

    with pytest.raises(DetectionOptimizationError, match="formal_configs"):
        build_candidate_config(matrix, "det_ir_raw_e50_candidate")


def test_rejects_yaml_that_is_not_a_mapping(tmp_path: Path) -> None:
    path = _write_matrix(tmp_path, ["not", "a", "mapping"])

    with pytest.raises(DetectionOptimizationError, match="matrix must be a mapping"):
        load_optimization_matrix(path)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (
            "version: detection_optimization_v1",
            "version: detection_optimization_v1\nversion: detection_optimization_v1",
        ),
        ("  batch: 8", "  batch: 8\n  batch: 8"),
        (
            "  - candidate_id: det_ir_raw_e50_candidate",
            "  - candidate_id: det_ir_raw_e50_candidate\n"
            "    candidate_id: det_ir_raw_e50_candidate",
        ),
    ],
)
def test_rejects_duplicate_yaml_mapping_keys(
    tmp_path: Path,
    original: str,
    replacement: str,
) -> None:
    source = REAL_MATRIX.read_text(encoding="utf-8")
    path = tmp_path / "duplicate.yaml"
    path.write_text(source.replace(original, replacement, 1), encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="duplicate mapping key"):
        load_optimization_matrix(path)


def test_normalizes_yaml_constructor_value_error_for_huge_integer(tmp_path: Path) -> None:
    source = REAL_MATRIX.read_text(encoding="utf-8")
    path = tmp_path / "huge-integer.yaml"
    path.write_text(
        source.replace(
            "minimum_map50_gain: 0.005",
            f"minimum_map50_gain: {'9' * 5000}",
            1,
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        DetectionOptimizationError,
        match="cannot read optimization matrix",
    ):
        load_optimization_matrix(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("version", "detection_optimization_v2", "version"),
        ("seed", 20260706, "seed"),
        ("seed", True, "seed"),
        ("selection_split", "test", "selection_split must be val"),
        ("minimum_map50_gain", 0.006, "minimum_map50_gain"),
        ("minimum_map50_gain", -0.001, "minimum_map50_gain"),
        ("minimum_map50_gain", 1.001, "minimum_map50_gain"),
        ("minimum_map50_gain", math.nan, "minimum_map50_gain"),
        ("minimum_map50_gain", math.inf, "minimum_map50_gain"),
        ("minimum_map50_gain", True, "minimum_map50_gain"),
    ],
)
def test_rejects_invalid_frozen_top_level_values(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    data = _matrix_data()
    data[field] = value

    with pytest.raises(DetectionOptimizationError, match=message):
        load_optimization_matrix(_write_matrix(tmp_path, data))


def test_rejects_minimum_map50_gain_that_overflows_float(tmp_path: Path) -> None:
    data = _matrix_data()
    data["minimum_map50_gain"] = 10**400

    with pytest.raises(DetectionOptimizationError, match="minimum_map50_gain"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("device", ""),
        ("device", 0),
        ("batch", 16),
        ("batch", 0),
        ("batch", True),
        ("workers", -1),
        ("workers", False),
    ],
)
def test_rejects_invalid_execution_defaults(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    data = _matrix_data()
    data["execution"][field] = value  # type: ignore[index]

    with pytest.raises(DetectionOptimizationError, match=field):
        load_optimization_matrix(_write_matrix(tmp_path, data))


@pytest.mark.parametrize(
    "formal_configs",
    [
        {"IR": "detection/configs/det_ir_v1.yaml"},
        {
            "IR": "detection/configs/det_ir_v1.yaml",
            "SAR": "detection/configs/det_sar_v1.yaml",
            "RGB": "detection/configs/det_ir_v1.yaml",
        },
    ],
)
def test_rejects_missing_or_extra_formal_sensor_keys(
    tmp_path: Path,
    formal_configs: dict[str, str],
) -> None:
    data = _matrix_data()
    data["formal_configs"] = formal_configs

    with pytest.raises(DetectionOptimizationError, match="formal_configs"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("formal_configs", "IR", "../det_ir_v1.yaml"),
        ("formal_configs", "IR", "C:/outside/det_ir_v1.yaml"),
        ("candidate", "data_yaml", "../dataset.yaml"),
        ("candidate", "data_yaml", "C:/outside/dataset.yaml"),
        ("candidate", "output_root", "../candidate"),
        ("candidate", "output_root", "C:/outside/candidate"),
    ],
)
def test_rejects_absolute_or_escaping_repository_paths(
    tmp_path: Path,
    section: str,
    key: str,
    value: str,
) -> None:
    data = _matrix_data()
    if section == "candidate":
        data["candidates"][0][key] = value  # type: ignore[index]
    else:
        data[section][key] = value  # type: ignore[index]

    with pytest.raises(DetectionOptimizationError, match="repository-relative"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


@pytest.mark.parametrize("field", ["candidate_id", "run_name", "output_root"])
def test_rejects_duplicate_candidate_identity(tmp_path: Path, field: str) -> None:
    data = _matrix_data()
    data["candidates"][1][field] = data["candidates"][0][field]  # type: ignore[index]

    with pytest.raises(DetectionOptimizationError, match="unique"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


def test_rejects_wrong_candidate_sensor_set(tmp_path: Path) -> None:
    data = _matrix_data()
    data["candidates"][2]["sensor_type"] = "RGB"  # type: ignore[index]

    with pytest.raises(DetectionOptimizationError, match="sensor_type"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


def test_rejects_unsupported_process_mode(tmp_path: Path) -> None:
    data = _matrix_data()
    data["candidates"][0]["process_version"] = "denoise_heavy"  # type: ignore[index]

    with pytest.raises(DetectionOptimizationError, match="process_version"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


@pytest.mark.parametrize("epochs", [0, -1, True, 50.0])
def test_rejects_non_positive_integer_epochs(tmp_path: Path, epochs: object) -> None:
    data = _matrix_data()
    data["candidates"][0]["epochs"] = epochs  # type: ignore[index]

    with pytest.raises(DetectionOptimizationError, match="epochs"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


def test_rejects_run_name_that_omits_candidate_id(tmp_path: Path) -> None:
    data = _matrix_data()
    data["candidates"][0]["run_name"] = "ir_e50"

    with pytest.raises(DetectionOptimizationError, match="run_name"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


def test_rejects_output_path_that_omits_candidate_id(tmp_path: Path) -> None:
    data = _matrix_data()
    data["candidates"][0]["output_root"] = (
        "artifacts/models/detection_candidates/ir_e50"
    )

    with pytest.raises(DetectionOptimizationError, match="output_root"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


def test_rejects_formal_output_collision(tmp_path: Path) -> None:
    data = _matrix_data()
    data["candidates"][0]["output_root"] = "artifacts/models/detection/det_ir_v1"

    with pytest.raises(DetectionOptimizationError, match="formal output"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


def test_rejects_noncanonical_candidate_data_yaml(tmp_path: Path) -> None:
    data = _matrix_data()
    data["candidates"][0]["data_yaml"] = "artifacts/other/dataset.yaml"

    with pytest.raises(DetectionOptimizationError, match="candidate matrix"):
        load_optimization_matrix(_write_matrix(tmp_path, data))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate_id", "det_ir_raw_e51_candidate"),
        ("sensor_type", "SAR"),
        ("process_version", "denoise_light"),
        ("epochs", 51),
    ],
)
def test_rejects_incorrect_exact_candidate_mapping(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    data = _matrix_data()
    data["candidates"][0][field] = value  # type: ignore[index]

    with pytest.raises(DetectionOptimizationError, match="candidate matrix"):
        load_optimization_matrix(_write_matrix(tmp_path, data))
