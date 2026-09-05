"""Tests for the frozen detector optimization candidate matrix."""

from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import fields
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image
import pytest
import yaml

import detection.optimization as optimization
import detection.experiment as experiment
from detection.experiment import load_experiment_config
from detection.optimization import (
    DetectionOptimizationError,
    build_candidate_config,
    build_execution_plan,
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
SPLIT_COUNTS = {
    "IR": {"train": 380, "val": 77, "test": 83},
    "SAR": {"train": 160, "val": 27, "test": 23},
}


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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _png_bytes(value: int, size: tuple[int, int] = (640, 512)) -> bytes:
    stream = BytesIO()
    Image.new("L", size, color=value).save(stream, format="PNG")
    return stream.getvalue()


def _write_sensor_view(
    dataset_root: Path,
    sensor: str,
    *,
    processed: bool = False,
    source_rows: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    view_root = dataset_root / "views" / sensor.lower()
    view_root.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []
    source_by_filename = {
        row["filename"]: row for row in source_rows or []
    }
    image_bytes = _png_bytes(95 if processed else 80)
    for split, count in SPLIT_COUNTS[sensor].items():
        entries: list[str] = []
        for index in range(count):
            filename = f"{sensor.lower()}_{split}_{index:04d}.png"
            image = dataset_root / "images" / split / filename
            label = dataset_root / "labels" / split / f"{Path(filename).stem}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(image_bytes)
            label.write_text(f"0 0.5 0.5 0.2 0.2 # {index}\n", encoding="utf-8")
            entries.append(f"./../../images/{split}/{filename}")
            source = source_by_filename.get(filename)
            manifest_rows.append(
                {
                    "image_path": image.relative_to(dataset_root).as_posix(),
                    "label_path": label.relative_to(dataset_root).as_posix(),
                    "filename": filename,
                    "split": split,
                    "sensor_type": sensor,
                    "image_sha256": (
                        source["image_sha256"] if processed and source else _sha256(image)
                    ),
                    "label_sha256": (
                        source["label_sha256"] if processed and source else _sha256(label)
                    ),
                }
            )
        (view_root / f"{split}.txt").write_text(
            "\n".join(entries) + "\n",
            encoding="utf-8",
        )
    (view_root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "train": "train.txt",
                "val": "val.txt",
                "test": "test.txt",
                "names": {0: "target"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return manifest_rows


def _augmentation_report(
    *,
    mode: str = "denoise_light",
    ir_mode: str = "denoise_light",
    sar_mode: str = "denoise_light",
) -> str:
    parameters = {
        "raw": (),
        "denoise_light": ("- median_filter_size: 3",),
        "brightness": ("- factor: 1.05",),
        "sharpen": ("- radius: 1.0", "- percent: 125", "- threshold: 4"),
    }
    lines = [
        "# Augmentation Report",
        "",
        "Input dataset: `artifacts/yolo_dataset`",
        "Output dataset: `.`",
        f"Mode: `{mode}`",
        f"IR mode: `{ir_mode}`",
        f"SAR mode: `{sar_mode}`",
        "Brightness factor override: None",
        "",
        (
            "Labels were copied without modification. No IR/SAR paired or "
            "synchronized augmentation was applied."
        ),
        "",
        "## Parameters",
        "",
    ]
    for sensor, effective_mode in (("IR", ir_mode), ("SAR", sar_mode)):
        backend = "copy" if effective_mode == "raw" else "pillow"
        lines.extend(
            (
                f"### {sensor} / {effective_mode}",
                f"- backend: {backend}",
                *parameters[effective_mode],
                "",
            )
        )
    lines.extend(
        (
            "## Counts",
            "",
            "- train: 160",
            "- val: 27",
            "- test: 23",
            "",
            "## Sensor Counts",
            "",
            "- SAR: 210",
            "",
            "## Mode Counts",
            "",
            f"- {sar_mode}: 210",
            "",
        )
    )
    return "\n".join(lines)


def _write_processed_metadata(root: Path, rows: list[dict[str, str]]) -> None:
    with (root / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "split_manifest.json").write_text("{}\n", encoding="utf-8")
    (root / "augmentation_report.md").write_text(
        _augmentation_report(), encoding="utf-8"
    )


def _write_frozen_manifest(repository: Path, rows: list[dict[str, str]]) -> Path:
    path = repository / "docs" / "base_split_manifest.csv"
    path.parent.mkdir()
    fieldnames = (
        "filename",
        "split",
        "group",
        "sensor_type",
        "scene_label",
        "image_sha256",
        "label_sha256",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    "filename": row["filename"],
                    "split": row["split"],
                    "group": str(index // 10),
                    "sensor_type": row["sensor_type"],
                    "scene_label": "air",
                    "image_sha256": row["image_sha256"],
                    "label_sha256": row["label_sha256"],
                }
            )
    return path


def _rename_manifest_sample(path: Path, old_name: str, new_name: str) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or ())
    matched = False
    for row in rows:
        if row.get("filename") != old_name:
            continue
        matched = True
        row["filename"] = new_name
        if "image_path" in row:
            row["image_path"] = str(
                Path(row["image_path"]).with_name(new_name)
            ).replace("\\", "/")
        if "label_path" in row:
            row["label_path"] = str(
                Path(row["label_path"]).with_name(f"{Path(new_name).stem}.txt")
            ).replace("\\", "/")
    assert matched
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _rename_view_sample(
    dataset_root: Path,
    sensor: str,
    split: str,
    old_name: str,
    new_name: str,
) -> None:
    old_image = dataset_root / "images" / split / old_name
    old_label = dataset_root / "labels" / split / f"{Path(old_name).stem}.txt"
    old_image.rename(old_image.with_name(new_name))
    old_label.rename(old_label.with_name(f"{Path(new_name).stem}.txt"))
    list_path = dataset_root / "views" / sensor.lower() / f"{split}.txt"
    source = list_path.read_text(encoding="utf-8")
    list_path.write_text(source.replace(old_name, new_name), encoding="utf-8")


@pytest.fixture
def synthetic_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, optimization.OptimizationMatrix]:
    repository = tmp_path / "repository"
    config_root = repository / "detection" / "configs"
    config_root.mkdir(parents=True)
    for name in ("det_ir_v1.yaml", "det_sar_v1.yaml", "detection_optimization_v1.yaml"):
        source = ROOT / "detection" / "configs" / name
        (config_root / name).write_bytes(source.read_bytes())
    monkeypatch.setattr(optimization, "REPOSITORY_ROOT", repository)
    monkeypatch.setattr(experiment, "REPOSITORY_ROOT", repository)
    matrix = load_optimization_matrix(config_root / "detection_optimization_v1.yaml")
    return repository, matrix


@pytest.fixture
def complete_synthetic_repository(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> tuple[Path, optimization.OptimizationMatrix]:
    repository, matrix = synthetic_repository
    raw_root = repository / "artifacts" / "yolo_dataset"
    raw_rows = _write_sensor_view(raw_root, "IR")
    raw_rows.extend(_write_sensor_view(raw_root, "SAR"))
    _write_frozen_manifest(repository, raw_rows)
    processed_root = repository / "artifacts" / "yolo_dataset_denoise_light"
    rows = _write_sensor_view(
        processed_root,
        "SAR",
        processed=True,
        source_rows=raw_rows,
    )
    _write_processed_metadata(processed_root, rows)
    return repository, matrix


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


def test_execution_plan_is_validation_only_deterministic_and_sorted(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = synthetic_repository

    first = build_execution_plan(matrix, require_datasets=False)
    second = build_execution_plan(matrix, require_datasets=False)

    assert first == second
    assert first["matrix_sha256"] == _sha256(matrix.source_path)
    assert first["seed"] == 20260705
    assert first["selection_split"] == "val"
    assert first["minimum_map50_gain"] == pytest.approx(0.005)
    assert first["test_access"] is False
    assert first["execution"] == {"device": "0", "batch": 8, "workers": 4}
    candidates = first["candidates"]
    assert isinstance(candidates, list)
    assert [item["candidate_id"] for item in candidates] == sorted(EXPECTED_IDS)
    assert [item["command"] for item in candidates] == [
        "python -m tools.run_detection_optimization train --matrix "
        "detection/configs/detection_optimization_v1.yaml --candidate "
        f"{candidate_id}"
        for candidate_id in sorted(EXPECTED_IDS)
    ]
    assert all(item["run_project"] == "artifacts/runs/detection" for item in candidates)
    assert all("detection.evaluate" not in item["command"] for item in candidates)
    assert not (repository / "artifacts").exists()


def test_execution_plan_is_recursive_strict_json(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = synthetic_repository

    plan = build_execution_plan(matrix, require_datasets=False)

    def assert_strict_json(value: object) -> None:
        if isinstance(value, dict):
            assert all(type(key) is str and key for key in value)
            for item in value.values():
                assert_strict_json(item)
        elif isinstance(value, list):
            for item in value:
                assert_strict_json(item)
        else:
            assert value is None or type(value) in {str, int, float, bool}

    assert_strict_json(plan)
    assert json.dumps(plan, sort_keys=True, allow_nan=False)


def test_plan_requires_candidate_dataset_when_requested(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = synthetic_repository

    with pytest.raises(DetectionOptimizationError, match="dataset YAML does not exist"):
        build_execution_plan(matrix)


def test_valid_raw_and_processed_datasets_pass_preflight(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository

    plan = build_execution_plan(matrix)

    assert len(plan["candidates"]) == 4
    processed = next(
        item for item in plan["candidates"] if item["process_version"] == "denoise_light"
    )
    assert processed["dataset_evidence"]["sample_count"] == 210
    assert len(processed["dataset_evidence"]["image_content_sha256"]) == 64
    assert len(processed["dataset_evidence"]["augmentation_report_sha256"]) == 64
    raw_image = repository / "artifacts/yolo_dataset/images/train/sar_train_0000.png"
    processed_image = (
        repository
        / "artifacts/yolo_dataset_denoise_light/images/train/sar_train_0000.png"
    )
    manifest = repository / "artifacts/yolo_dataset_denoise_light/split_manifest.csv"
    row = next(
        item
        for item in csv.DictReader(manifest.read_text(encoding="utf-8").splitlines())
        if item["filename"] == "sar_train_0000.png"
    )
    assert row["image_sha256"] == _sha256(raw_image)
    assert row["image_sha256"] != _sha256(processed_image)


def test_plan_accepts_global_and_sensor_override_augmentation_reports(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    report_path = (
        repository
        / "artifacts/yolo_dataset_denoise_light/augmentation_report.md"
    )

    global_report_sha256 = _sha256(report_path)
    global_plan = build_execution_plan(matrix)
    report_path.write_text(
        _augmentation_report(mode="raw", ir_mode="raw", sar_mode="denoise_light"),
        encoding="utf-8",
    )
    override_plan = build_execution_plan(matrix)

    global_candidate = next(
        item
        for item in global_plan["candidates"]
        if item["process_version"] == "denoise_light"
    )
    override_candidate = next(
        item
        for item in override_plan["candidates"]
        if item["process_version"] == "denoise_light"
    )
    assert global_candidate["dataset_evidence"]["augmentation_report_sha256"] == (
        global_report_sha256
    )
    assert override_candidate["dataset_evidence"]["augmentation_report_sha256"] == (
        _sha256(report_path)
    )
    assert global_candidate["dataset_evidence"]["augmentation_report_sha256"] != (
        override_candidate["dataset_evidence"]["augmentation_report_sha256"]
    )


@pytest.mark.parametrize("effective_mode", ["brightness", "sharpen", "raw"])
def test_plan_rejects_wrong_effective_augmentation_mode(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    effective_mode: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    report_path = (
        repository
        / "artifacts/yolo_dataset_denoise_light/augmentation_report.md"
    )
    report_path.write_text(
        _augmentation_report(sar_mode=effective_mode), encoding="utf-8"
    )

    with pytest.raises(
        DetectionOptimizationError,
        match="SAR mode must equal candidate process_version denoise_light",
    ):
        build_execution_plan(matrix)


def test_plan_rejects_duplicate_or_missing_augmentation_contract_fields(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    report_path = (
        repository
        / "artifacts/yolo_dataset_denoise_light/augmentation_report.md"
    )
    valid = _augmentation_report()
    invalid_reports = (
        (
            valid.replace(
                "Mode: `denoise_light`", "Mode: `denoise_light`\nMode: `raw`", 1
            ),
            "exactly one Mode field",
        ),
        (
            valid.replace(
                "IR mode: `denoise_light`",
                "IR mode: `denoise_light`\nIR mode: `raw`",
            ),
            "exactly one IR mode field",
        ),
        (
            valid.replace(
                "SAR mode: `denoise_light`",
                "SAR mode: `denoise_light`\nSAR mode: `raw`",
            ),
            "exactly one SAR mode field",
        ),
        (valid.replace("SAR mode: `denoise_light`\n", ""), "exactly one SAR mode field"),
        (valid.replace("### SAR / denoise_light\n", ""), "exactly one SAR heading"),
        (
            valid.replace("### SAR / denoise_light", "### SAR / raw"),
            "SAR heading does not match its mode field",
        ),
        (
            valid.replace(
                "### SAR / denoise_light", "### SAR / `denoise_light`"
            ),
            "malformed SAR heading",
        ),
        (
            valid.replace(
                "### SAR / denoise_light",
                "### SAR / denoise_light\n### SAR / denoise_light",
            ),
            "exactly one SAR heading",
        ),
    )

    for report, message in invalid_reports:
        report_path.write_text(report, encoding="utf-8")
        with pytest.raises(DetectionOptimizationError, match=message):
            build_execution_plan(matrix)


@pytest.mark.parametrize(
    "spoofed_field",
    [
        "SAR mode: denoise_light",
        "SAR mode: ``denoise_light``",
        "SAR mode: `denoise_light` `raw`",
    ],
)
def test_plan_rejects_malformed_or_backtick_spoofed_augmentation_mode(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    spoofed_field: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    report_path = (
        repository
        / "artifacts/yolo_dataset_denoise_light/augmentation_report.md"
    )
    report_path.write_text(
        _augmentation_report().replace(
            "SAR mode: `denoise_light`", spoofed_field
        ),
        encoding="utf-8",
    )

    with pytest.raises(DetectionOptimizationError, match="malformed SAR mode field"):
        build_execution_plan(matrix)


def test_plan_rejects_non_utf8_augmentation_report(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    report_path = (
        repository
        / "artifacts/yolo_dataset_denoise_light/augmentation_report.md"
    )
    report_path.write_bytes(b"# Augmentation Report\nSAR mode: `denoise_light`\n\xff")

    with pytest.raises(
        DetectionOptimizationError, match="cannot read augmentation_report.md as UTF-8"
    ):
        build_execution_plan(matrix)


def test_plan_rejects_wrong_formal_count(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    train_list = repository / "artifacts/yolo_dataset/views/ir/train.txt"
    entries = train_list.read_text(encoding="utf-8").splitlines()
    train_list.write_text("\n".join(entries[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="train count mismatch"):
        build_execution_plan(matrix)


@pytest.mark.parametrize("mode", ["duplicate", "leak"])
def test_plan_rejects_duplicate_or_cross_split_dataset_entries(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    mode: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    view = repository / "artifacts/yolo_dataset/views/ir"
    if mode == "duplicate":
        entries = (view / "train.txt").read_text(encoding="utf-8").splitlines()
        entries[-1] = entries[0]
        (view / "train.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")
        message = "duplicate dataset image path"
    else:
        train_entry = (view / "train.txt").read_text(encoding="utf-8").splitlines()[0]
        val_entries = (view / "val.txt").read_text(encoding="utf-8").splitlines()
        val_entries[-1] = train_entry
        (view / "val.txt").write_text("\n".join(val_entries) + "\n", encoding="utf-8")
        message = "cross-split leakage"

    with pytest.raises(DetectionOptimizationError, match=message):
        build_execution_plan(matrix)


def test_plan_rejects_cross_sensor_manifest_membership(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    view = repository / "artifacts/yolo_dataset/views/ir"
    entries = (view / "train.txt").read_text(encoding="utf-8").splitlines()
    entries[-1] = "./../../images/train/sar_train_0000.png"
    (view / "train.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="raw manifest membership"):
        build_execution_plan(matrix)


def test_plan_accepts_manifest_authoritative_neutral_processed_filename(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    old_name = "sar_train_0000.png"
    new_name = "frame_train_0000.png"
    raw_root = repository / "artifacts/yolo_dataset"
    processed_root = repository / "artifacts/yolo_dataset_denoise_light"
    _rename_view_sample(raw_root, "SAR", "train", old_name, new_name)
    _rename_view_sample(processed_root, "SAR", "train", old_name, new_name)
    _rename_manifest_sample(
        repository / "docs/base_split_manifest.csv", old_name, new_name
    )
    _rename_manifest_sample(processed_root / "split_manifest.csv", old_name, new_name)

    plan = build_execution_plan(matrix)

    assert any(
        item["candidate_id"] == "det_sar_denoise_light_e50_candidate"
        for item in plan["candidates"]
    )


def test_plan_accepts_misleading_prefix_when_frozen_manifest_says_ir(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    old_name = "ir_train_0000.png"
    new_name = "sar_looking_but_manifest_ir.png"
    raw_root = repository / "artifacts/yolo_dataset"
    _rename_view_sample(raw_root, "IR", "train", old_name, new_name)
    _rename_manifest_sample(
        repository / "docs/base_split_manifest.csv", old_name, new_name
    )

    plan = build_execution_plan(matrix)

    assert any(item["sensor_type"] == "IR" for item in plan["candidates"])


def test_plan_rejects_same_prefix_unlisted_raw_substitute(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    raw_root = repository / "artifacts/yolo_dataset"
    image = raw_root / "images/train/ir_train_unlisted.png"
    label = raw_root / "labels/train/ir_train_unlisted.txt"
    image.write_bytes(_png_bytes(80))
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    list_path = raw_root / "views/ir/train.txt"
    entries = list_path.read_text(encoding="utf-8").splitlines()
    entries[-1] = "./../../images/train/ir_train_unlisted.png"
    list_path.write_text("\n".join(entries) + "\n", encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="raw manifest membership"):
        build_execution_plan(matrix)


def test_plan_rejects_raw_list_split_drift(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    raw_root = repository / "artifacts/yolo_dataset"
    source_image = raw_root / "images/train/ir_train_0000.png"
    source_label = raw_root / "labels/train/ir_train_0000.txt"
    drifted_image = raw_root / "images/val/ir_train_0000.png"
    drifted_label = raw_root / "labels/val/ir_train_0000.txt"
    drifted_image.write_bytes(source_image.read_bytes())
    drifted_label.write_bytes(source_label.read_bytes())
    list_path = raw_root / "views/ir/val.txt"
    entries = list_path.read_text(encoding="utf-8").splitlines()
    entries[-1] = "./../../images/val/ir_train_0000.png"
    list_path.write_text("\n".join(entries) + "\n", encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="raw manifest split mismatch"):
        build_execution_plan(matrix)


@pytest.mark.parametrize("kind", ["image", "label"])
def test_plan_rejects_raw_content_hash_drift(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    kind: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    suffix = ".png" if kind == "image" else ".txt"
    path = (
        repository
        / "artifacts/yolo_dataset"
        / f"{kind}s/train/ir_train_0000{suffix}"
    )
    path.write_bytes(_png_bytes(81) if kind == "image" else b"altered-label\n")

    with pytest.raises(DetectionOptimizationError, match=rf"raw {kind} SHA256 mismatch"):
        build_execution_plan(matrix)


def test_plan_rejects_missing_dataset_image(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    (repository / "artifacts/yolo_dataset/images/test/ir_test_0000.png").unlink()

    with pytest.raises(DetectionOptimizationError, match="image does not exist"):
        build_execution_plan(matrix)


def test_plan_rejects_image_label_stem_mismatch(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    label = repository / "artifacts/yolo_dataset/labels/test/ir_test_0000.txt"
    label.rename(label.with_name("ir_test_wrong.txt"))

    with pytest.raises(DetectionOptimizationError, match="image-label stem mismatch"):
        build_execution_plan(matrix)


def test_plan_rejects_missing_dataset_label(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    (repository / "artifacts/yolo_dataset/labels/test/ir_test_0000.txt").unlink()

    with pytest.raises(DetectionOptimizationError, match="label does not exist"):
        build_execution_plan(matrix)


def test_plan_rejects_processed_manifest_membership_mismatch(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    manifest = repository / "artifacts/yolo_dataset_denoise_light/split_manifest.csv"
    rows = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()))
    rows[0]["filename"] = "not_the_selected_image.png"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(DetectionOptimizationError, match="manifest.*membership"):
        build_execution_plan(matrix)


def test_plan_rejects_processed_manifest_wrong_sensor(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    manifest = repository / "artifacts/yolo_dataset_denoise_light/split_manifest.csv"
    rows = list(csv.DictReader(manifest.read_text(encoding="utf-8").splitlines()))
    rows[0]["sensor_type"] = "IR"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(DetectionOptimizationError, match="wrong sensor"):
        build_execution_plan(matrix)


def test_plan_rejects_altered_processed_label(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    path = (
        repository
        / "artifacts/yolo_dataset_denoise_light"
        / "labels/train/sar_train_0000.txt"
    )
    path.write_bytes(b"altered")

    with pytest.raises(DetectionOptimizationError, match="processed label SHA256 mismatch"):
        build_execution_plan(matrix)


def test_plan_rejects_altered_canonical_source_image(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    source = repository / "artifacts/yolo_dataset/images/train/sar_train_0000.png"
    source.write_bytes(_png_bytes(81))

    with pytest.raises(DetectionOptimizationError, match="raw source image SHA256 mismatch"):
        build_execution_plan(matrix)


def test_processed_image_bytes_change_plan_evidence(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    first = build_execution_plan(matrix)
    processed = (
        repository
        / "artifacts/yolo_dataset_denoise_light/images/train/sar_train_0000.png"
    )
    processed.write_bytes(_png_bytes(96))

    second = build_execution_plan(matrix)

    first_candidate = next(
        item for item in first["candidates"] if item["process_version"] == "denoise_light"
    )
    second_candidate = next(
        item for item in second["candidates"] if item["process_version"] == "denoise_light"
    )
    assert first_candidate["dataset_evidence"]["image_content_sha256"] != (
        second_candidate["dataset_evidence"]["image_content_sha256"]
    )


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"not-an-image", "cannot decode processed image"),
        (_png_bytes(95, (32, 32)), "processed image dimensions mismatch"),
    ],
)
def test_plan_rejects_invalid_processed_image(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    content: bytes,
    message: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    processed = (
        repository
        / "artifacts/yolo_dataset_denoise_light/images/train/sar_train_0000.png"
    )
    processed.write_bytes(content)

    with pytest.raises(DetectionOptimizationError, match=message):
        build_execution_plan(matrix)


@pytest.mark.parametrize(
    "metadata_name",
    ["split_manifest.csv", "split_manifest.json", "augmentation_report.md"],
)
def test_plan_requires_processed_metadata(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    metadata_name: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    (repository / "artifacts/yolo_dataset_denoise_light" / metadata_name).unlink()

    with pytest.raises(DetectionOptimizationError, match=metadata_name):
        build_execution_plan(matrix)


def test_plan_rejects_formal_output_overlap_after_load(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = synthetic_repository
    object.__setattr__(
        matrix.candidates[0],
        "output_root",
        repository / "artifacts/models/detection/det_ir_v1",
    )

    with pytest.raises(DetectionOptimizationError, match="formal model directory"):
        build_execution_plan(matrix, require_datasets=False)


def test_plan_rejects_output_path_escape_after_load(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = synthetic_repository
    object.__setattr__(matrix.candidates[0], "output_root", repository.parent / "escape")

    with pytest.raises(DetectionOptimizationError, match="output_root"):
        build_execution_plan(matrix, require_datasets=False)


def test_plan_rejects_output_symlink_escape_after_load(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = synthetic_repository
    output_parent = repository / "artifacts/models/detection_candidates"
    output_parent.parent.mkdir(parents=True)
    outside = repository.parent / "outside"
    outside.mkdir()
    try:
        output_parent.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")

    with pytest.raises(DetectionOptimizationError, match="symlink escape"):
        build_execution_plan(matrix, require_datasets=False)


def test_plan_rejects_dataset_list_symlink_escape(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    list_path = repository / "artifacts/yolo_dataset/views/ir/train.txt"
    outside = repository.parent / "outside-train.txt"
    outside.write_bytes(list_path.read_bytes())
    list_path.unlink()
    try:
        list_path.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"file symlinks unavailable: {exc}")

    with pytest.raises(DetectionOptimizationError, match="symlink escape"):
        build_execution_plan(matrix)


@pytest.mark.parametrize("kind", ["images", "labels"])
def test_plan_rejects_dataset_split_directory_symlink_escape(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    kind: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    split_directory = repository / "artifacts/yolo_dataset" / kind / "test"
    outside = repository.parent / f"outside-{kind}-test"
    split_directory.rename(outside)
    try:
        split_directory.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory symlinks are not supported on this platform: {exc}")

    singular = "image" if kind == "images" else "label"
    with pytest.raises(
        DetectionOptimizationError,
        match=rf"dataset {singular}.*symlink escape",
    ):
        build_execution_plan(matrix)


def test_plan_rejects_individual_image_symlink_escape(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    image = repository / "artifacts/yolo_dataset/images/test/ir_test_0000.png"
    outside = repository.parent / "outside-image.png"
    image.rename(outside)
    try:
        image.symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"file symlinks are not supported on this platform: {exc}")

    with pytest.raises(
        DetectionOptimizationError,
        match=r"dataset image.*(?:escapes|symlink escape)",
    ):
        build_execution_plan(matrix)


def test_plan_rejects_individual_label_symlink_escape(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    label = repository / "artifacts/yolo_dataset/labels/test/ir_test_0000.txt"
    outside = repository.parent / "outside-label.txt"
    label.rename(outside)
    try:
        label.symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"file symlinks are not supported on this platform: {exc}")

    with pytest.raises(
        DetectionOptimizationError,
        match=r"dataset label.*symlink escape",
    ):
        build_execution_plan(matrix)


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("base_model: yolov8n.pt", "base_model: yolov8s.pt", "base_model"),
        (
            "run_project: artifacts/runs/detection",
            "run_project: artifacts/runs/detection_optimization_v1",
            "run_project",
        ),
    ],
)
def test_plan_revalidates_formal_candidate_contract_at_operation_time(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    original: str,
    replacement: str,
    message: str,
) -> None:
    _repository, matrix = synthetic_repository
    formal_path = matrix.formal_configs["IR"]
    formal_path.write_text(
        formal_path.read_text(encoding="utf-8").replace(original, replacement),
        encoding="utf-8",
    )

    with pytest.raises(DetectionOptimizationError, match=message):
        build_execution_plan(matrix, require_datasets=False)


def test_plan_rejects_mutated_formal_model_directory(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = synthetic_repository
    formal_path = matrix.formal_configs["IR"]
    formal_path.write_text(
        formal_path.read_text(encoding="utf-8").replace(
            "artifact_dir: artifacts/models/detection/det_ir_v1",
            "artifact_dir: artifacts/models/other/det_ir_v1",
        ),
        encoding="utf-8",
    )

    with pytest.raises(DetectionOptimizationError, match="formal model directory"):
        build_execution_plan(matrix, require_datasets=False)


def test_plan_rejects_post_load_matrix_mutation(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = synthetic_repository
    object.__setattr__(matrix, "seed", 1)

    with pytest.raises(DetectionOptimizationError, match="matrix changed after load"):
        build_execution_plan(matrix, require_datasets=False)


def test_execution_plan_does_not_reference_test_evaluator() -> None:
    source = Path(optimization.__file__).read_text(encoding="utf-8")

    assert "detection.evaluate" not in source
    assert "evaluate_detector" not in source
