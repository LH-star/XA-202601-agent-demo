"""Tests for the frozen detector optimization candidate matrix."""

from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import fields
from decimal import Decimal
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import stat
from threading import Event, Thread
from types import SimpleNamespace

from PIL import Image
import pytest
import yaml

import detection.optimization as optimization
import detection.experiment as experiment
import tools.run_detection_optimization as optimization_cli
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
REPORT_ROOT = Path("artifacts/experiments/detection_optimization_v1")
CLASS_NAMES = ("soldier", "small_aircraft", "warship", "tank")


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
                "names": dict(enumerate(CLASS_NAMES)),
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
    splits = {split: [] for split in SPLIT_COUNTS["SAR"]}
    for row in rows:
        splits[row["split"]].append(
            {
                "stem": Path(row["filename"]).stem,
                "sensor": row["sensor_type"].lower(),
                "split": row["split"],
                "image_path": row["image_path"],
                "label_path": row["label_path"],
                "image_sha256": row["image_sha256"],
                "label_sha256": row["label_sha256"],
            }
        )
    manifest = {
        "counts": {split: len(entries) for split, entries in splits.items()},
        "classes": list(CLASS_NAMES),
        "splits": splits,
    }
    (root / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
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


def _rename_json_manifest_sample(path: Path, old_name: str, new_name: str) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    matched = False
    for entries in manifest["splits"].values():
        for entry in entries:
            if Path(entry["image_path"]).name != old_name:
                continue
            matched = True
            entry["stem"] = Path(new_name).stem
            entry["image_path"] = str(
                Path(entry["image_path"]).with_name(new_name)
            ).replace("\\", "/")
            entry["label_path"] = str(
                Path(entry["label_path"]).with_name(f"{Path(new_name).stem}.txt")
            ).replace("\\", "/")
    assert matched
    path.write_text(json.dumps(manifest, allow_nan=False) + "\n", encoding="utf-8")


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
    split_config = repository / "configs" / "data_split_v1.yaml"
    split_config.parent.mkdir(parents=True)
    split_config.write_bytes((ROOT / "configs/data_split_v1.yaml").read_bytes())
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
    assert len(processed["dataset_evidence"]["dataset_yaml_sha256"]) == 64
    assert len(processed["dataset_evidence"]["class_mapping_sha256"]) == 64
    assert len(processed["dataset_evidence"]["split_manifest_json_sha256"]) == 64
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


@pytest.mark.parametrize(
    "relative_yaml",
    [
        "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "artifacts/yolo_dataset_denoise_light/views/sar/dataset.yaml",
    ],
)
def test_plan_binds_raw_and_processed_dataset_yaml_class_mapping(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    relative_yaml: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    dataset_path = repository / relative_yaml

    plan = build_execution_plan(matrix)
    expected_mapping_hash = hashlib.sha256(
        json.dumps(
            list(CLASS_NAMES),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    evidence = next(
        item["dataset_evidence"]
        for item in plan["candidates"]
        if item["data_yaml"] == relative_yaml
    )

    assert evidence["dataset_yaml_sha256"] == _sha256(dataset_path)
    assert evidence["class_mapping_sha256"] == expected_mapping_hash


@pytest.mark.parametrize(
    ("names", "nc"),
    [
        (list(reversed(CLASS_NAMES)), None),
        (
            {
                1: CLASS_NAMES[1],
                0: CLASS_NAMES[0],
                2: CLASS_NAMES[2],
                3: CLASS_NAMES[3],
            },
            None,
        ),
        ({0: CLASS_NAMES[0], 1: CLASS_NAMES[1], 3: CLASS_NAMES[3]}, None),
        ([CLASS_NAMES[0], CLASS_NAMES[0], *CLASS_NAMES[2:]], None),
        ("soldier", None),
        (list(CLASS_NAMES), 3),
    ],
)
@pytest.mark.parametrize(
    "relative_yaml",
    [
        "artifacts/yolo_dataset/views/ir/dataset.yaml",
        "artifacts/yolo_dataset_denoise_light/views/sar/dataset.yaml",
    ],
)
def test_plan_rejects_raw_and_processed_dataset_class_mapping_drift(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    relative_yaml: str,
    names: object,
    nc: int | None,
) -> None:
    repository, matrix = complete_synthetic_repository
    dataset_path = repository / relative_yaml
    dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    dataset["names"] = names
    if nc is not None:
        dataset["nc"] = nc
    dataset_path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="class|names|nc"):
        build_execution_plan(matrix)


@pytest.mark.parametrize("artifact", ["dataset_yaml", "processed_json"])
def test_compare_rejects_dataset_evidence_drift_after_candidate_reports_are_written(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    artifact: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    _write_complete_comparison_artifacts(matrix)
    if artifact == "dataset_yaml":
        dataset_path = repository / "artifacts/yolo_dataset/views/ir/dataset.yaml"
        dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
        dataset["comment"] = "drift after training"
        dataset_path.write_text(
            yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8"
        )
    else:
        json_path = (
            repository
            / "artifacts/yolo_dataset_denoise_light/split_manifest.json"
        )
        json_path.write_text(
            json_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
        )

    with pytest.raises(DetectionOptimizationError, match="dataset_evidence"):
        optimization.compare_candidates(matrix)


@pytest.mark.parametrize(
    ("invalid_json", "message"),
    [
        ("{", "strict JSON"),
        (
            '{"counts":{"train":160,"val":27,"test":23},'
            '"splits":{"train":[],"val":[],"test":[]},"value":NaN}',
            "constant|finite",
        ),
        (
            '{"counts":{"train":160,"val":27,"test":23},'
            '"splits":{"train":[],"val":[],"test":[]},"value":Infinity}',
            "constant|finite",
        ),
        (
            '{"counts":{"train":160,"train":160,"val":27,"test":23},'
            '"splits":{"train":[],"val":[],"test":[]}}',
            "duplicate",
        ),
    ],
)
def test_plan_strictly_rejects_malformed_processed_json_manifest(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    invalid_json: str,
    message: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    path = repository / "artifacts/yolo_dataset_denoise_light/split_manifest.json"
    path.write_text(invalid_json, encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match=message):
        build_execution_plan(matrix)


@pytest.mark.parametrize("drift", ["hash", "path"])
def test_plan_rejects_processed_json_manifest_disagreeing_with_csv_and_view(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    drift: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    path = repository / "artifacts/yolo_dataset_denoise_light/split_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entry = manifest["splits"]["train"][0]
    if drift == "hash":
        entry["image_sha256"] = "0" * 64
    else:
        entry["image_path"] = manifest["splits"]["train"][1]["image_path"]
    path.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="JSON|json"):
        build_execution_plan(matrix)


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
    _rename_json_manifest_sample(
        processed_root / "split_manifest.json", old_name, new_name
    )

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


def test_full_preflight_never_decodes_test_images(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _repository, matrix = complete_synthetic_repository
    original_open = optimization.Image.open
    decoded_splits: set[str] = set()

    def guarded_open(path: object, *args: object, **kwargs: object) -> object:
        candidate = Path(path)  # type: ignore[arg-type]
        if "test" in candidate.parts:
            pytest.fail(f"test image decoded during integrity preflight: {candidate}")
        decoded_splits.update(set(candidate.parts) & {"train", "val"})
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(optimization.Image, "open", guarded_open)

    plan = build_execution_plan(matrix)

    assert plan["test_access"] is False
    assert decoded_splits == {"train", "val"}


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


def _training_report(
    config: experiment.DetectionExperimentConfig,
    *,
    metrics: dict[str, float] | None = None,
    optimization_block: dict[str, object] | None = None,
) -> dict[str, object]:
    report: dict[str, object] = {
        "model_id": config.model_id,
        "split": "val",
        "metrics": metrics
        or {"precision": 0.8, "recall": 0.7, "map50": 0.81, "map50_95": 0.6},
        "speed_ms": {},
        "model_version": config.version,
        "detector_id": config.detector_id,
        "sensor_type": config.sensor_type,
        "dataset_version": config.dataset_version,
        "process_version": config.process_version,
        "native_image_size": list(config.native_image_size),
        "model_input_size": [config.model_input_size, config.model_input_size],
        "seed": config.seed,
        "weight_sha256": _sha256(config.weight_path),
        "provenance": {
            "config_sha256": _sha256(config.source_path),
            "base_split_manifest_sha256": _sha256(
                optimization.REPOSITORY_ROOT / "docs/base_split_manifest.csv"
            ),
            "environment": {"python": "test"},
        },
    }
    if optimization_block is not None:
        report["optimization"] = optimization_block
    return report


def _candidate_plan_entry(
    plan: dict[str, object], candidate_id: str
) -> dict[str, object]:
    return next(
        item
        for item in plan["candidates"]  # type: ignore[union-attr]
        if item["candidate_id"] == candidate_id
    )


def _write_candidate_result(
    matrix: optimization.OptimizationMatrix,
    plan: dict[str, object],
    candidate_id: str,
    *,
    metrics: dict[str, float] | None = None,
) -> tuple[experiment.DetectionExperimentConfig, dict[str, object]]:
    config = build_candidate_config(matrix, candidate_id)
    config.output_root.mkdir(parents=True)
    config.weight_path.write_bytes(f"weight:{candidate_id}".encode())
    planned = _candidate_plan_entry(plan, candidate_id)
    block = {
        "candidate_id": candidate_id,
        "matrix_sha256": plan["matrix_sha256"],
        "selection_split": "val",
        "test_used": False,
        "test_integrity_checked": True,
        "effective_execution": {
            "device": config.device,
            "batch": config.batch,
            "workers": config.workers,
        },
        "dataset_evidence": planned["dataset_evidence"],
    }
    report = _training_report(config, metrics=metrics, optimization_block=block)
    config.metrics_path.write_text(
        json.dumps(report, allow_nan=False) + "\n", encoding="utf-8"
    )
    return config, report


def _write_formal_baseline(
    matrix: optimization.OptimizationMatrix,
    sensor: str,
    *,
    map50: float,
) -> tuple[experiment.DetectionExperimentConfig, dict[str, object]]:
    config = load_experiment_config(matrix.formal_configs[sensor])
    config.output_root.mkdir(parents=True)
    config.weight_path.write_bytes(f"formal:{sensor}".encode())
    report = _training_report(
        config,
        metrics={
            "precision": 0.7,
            "recall": 0.65,
            "map50": map50,
            "map50_95": 0.55,
        },
    )
    config.metrics_path.write_text(
        json.dumps(report, allow_nan=False) + "\n", encoding="utf-8"
    )
    return config, report


def _write_complete_comparison_artifacts(
    matrix: optimization.OptimizationMatrix,
) -> tuple[dict[str, object], dict[str, experiment.DetectionExperimentConfig]]:
    plan = build_execution_plan(matrix)
    configs: dict[str, experiment.DetectionExperimentConfig] = {}
    candidate_metrics = {
        "det_ir_raw_e50_candidate": {
            "precision": 0.80,
            "recall": 0.70,
            "map50": 0.804,
            "map50_95": 0.60,
        },
        "det_ir_raw_e100_candidate": {
            "precision": 0.82,
            "recall": 0.72,
            "map50": 0.805,
            "map50_95": 0.61,
        },
        "det_sar_raw_e50_candidate": {
            "precision": 0.76,
            "recall": 0.71,
            "map50": 0.79,
            "map50_95": 0.58,
        },
        "det_sar_denoise_light_e50_candidate": {
            "precision": 0.77,
            "recall": 0.73,
            "map50": 0.81,
            "map50_95": 0.59,
        },
    }
    for candidate_id, metrics in candidate_metrics.items():
        config, _report = _write_candidate_result(
            matrix, plan, candidate_id, metrics=metrics
        )
        configs[candidate_id] = config
    ir, _ = _write_formal_baseline(matrix, "IR", map50=0.8)
    sar, _ = _write_formal_baseline(matrix, "SAR", map50=0.78)
    configs["IR"] = ir
    configs["SAR"] = sar
    return plan, configs


def _fake_candidate_training_result(
    config: experiment.DetectionExperimentConfig,
    *,
    split: str = "val",
) -> experiment.TrainResult:
    run_directory = config.run_project / config.run_name
    run_weight = run_directory / "weights/best.pt"
    run_weight.parent.mkdir(parents=True)
    run_weight.write_bytes(b"run-weight")
    config.output_root.mkdir(parents=True)
    config.weight_path.write_bytes(b"candidate-weight")
    report = _training_report(config)
    report["split"] = split
    config.metrics_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
    return experiment.TrainResult(config.weight_path, config.metrics_path, report)


def _candidate_lock_path(repository: Path, candidate_id: str) -> Path:
    return repository / "artifacts/optimization_locks" / f"{candidate_id}.lock"


@pytest.mark.parametrize(
    ("overrides", "expected_execution"),
    [
        ({}, {"device": "0", "batch": 8, "workers": 4}),
        (
            {"device": "cuda:1", "batch": 3, "workers": 0},
            {"device": "cuda:1", "batch": 3, "workers": 0},
        ),
    ],
)
def test_train_candidate_dispatches_once_and_binds_execution_provenance(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    overrides: dict[str, object],
    expected_execution: dict[str, object],
) -> None:
    _repository, matrix = complete_synthetic_repository
    calls: list[tuple[experiment.DetectionExperimentConfig, bool]] = []

    def trainer(
        config: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        calls.append((config, overwrite))
        config.output_root.mkdir(parents=True)
        config.weight_path.write_bytes(b"candidate-weight")
        report = _training_report(config)
        config.metrics_path.write_text(
            json.dumps(report, allow_nan=False) + "\n", encoding="utf-8"
        )
        return experiment.TrainResult(config.weight_path, config.metrics_path, report)

    result = optimization.train_candidate(
        matrix,
        "det_ir_raw_e50_candidate",
        trainer=trainer,
        **overrides,
    )

    assert len(calls) == 1
    config, overwrite = calls[0]
    assert overwrite is False
    assert config.source_path == matrix.source_path
    assert config.data_path == matrix.candidates[0].data_yaml
    assert config.epochs == 50
    assert config.run_name == "det_ir_raw_e50_candidate"
    assert config.output_root == matrix.candidates[0].output_root
    assert {
        "device": config.device,
        "batch": config.batch,
        "workers": config.workers,
    } == expected_execution
    written = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert result.report == written
    assert written["optimization"] == {
        "candidate_id": "det_ir_raw_e50_candidate",
        "matrix_sha256": _sha256(matrix.source_path),
        "selection_split": "val",
        "test_used": False,
        "test_integrity_checked": True,
        "effective_execution": expected_execution,
        "dataset_evidence": _candidate_plan_entry(
            build_execution_plan(matrix), "det_ir_raw_e50_candidate"
        )["dataset_evidence"],
    }
    assert (
        len(written["optimization"]["dataset_evidence"]["dataset_yaml_sha256"])
        == 64
    )
    assert (
        len(written["optimization"]["dataset_evidence"]["class_mapping_sha256"])
        == 64
    )


def test_train_candidate_real_trainer_never_decodes_test_images(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, matrix = complete_synthetic_repository
    class_names = {0: "soldier", 1: "small_aircraft", 2: "warship", 3: "tank"}
    for dataset_path in (
        repository / "artifacts/yolo_dataset/views/ir/dataset.yaml",
        repository / "artifacts/yolo_dataset/views/sar/dataset.yaml",
        repository
        / "artifacts/yolo_dataset_denoise_light/views/sar/dataset.yaml",
    ):
        dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
        dataset["names"] = class_names
        dataset_path.write_text(
            yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8"
        )
    monkeypatch.setattr(
        experiment,
        "_FROZEN_SPLIT_MANIFEST",
        repository / "docs/base_split_manifest.csv",
    )
    original_open = experiment.Image.open
    decoded_splits: set[str] = set()

    def guarded_open(path: object, *args: object, **kwargs: object) -> object:
        image_path = Path(path)  # type: ignore[arg-type]
        if "test" in image_path.parts:
            pytest.fail(f"candidate training decoded test image: {image_path}")
        decoded_splits.update(set(image_path.parts) & {"train", "val"})
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(experiment.Image, "open", guarded_open)

    class FakeYolo:
        def __init__(self, _model: str) -> None:
            pass

        def train(self, **kwargs: object) -> object:
            save_dir = Path(str(kwargs["project"])) / str(kwargs["name"])
            weight = save_dir / "weights/best.pt"
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"candidate-weight")
            return type(
                "TrainingResult",
                (),
                {
                    "save_dir": save_dir,
                    "results_dict": {
                        "precision": 0.8,
                        "recall": 0.7,
                        "map50": 0.81,
                        "map50_95": 0.6,
                    },
                },
            )()

    result = optimization.train_candidate(
        matrix,
        "det_ir_raw_e50_candidate",
        trainer=lambda config, overwrite: experiment.train_detector(
            config,
            yolo_factory=FakeYolo,
            overwrite=overwrite,
        ),
    )

    assert result.report["optimization"]["test_used"] is False
    assert decoded_splits == {"train", "val"}


def test_train_candidate_rejects_unknown_id_before_preflight_or_trainer(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _repository, matrix = synthetic_repository
    monkeypatch.setattr(
        optimization,
        "build_execution_plan",
        lambda *_args, **_kwargs: pytest.fail("preflight must not run"),
    )

    with pytest.raises(DetectionOptimizationError, match="unknown candidate_id: missing"):
        optimization.train_candidate(
            matrix,
            "missing",
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"device": ""}, "device"),
        ({"device": "   "}, "device"),
        ({"batch": 0}, "batch"),
        ({"batch": -1}, "batch"),
        ({"batch": True}, "batch"),
        ({"workers": -1}, "workers"),
        ({"workers": False}, "workers"),
    ],
)
def test_train_candidate_rejects_invalid_overrides_before_trainer(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    overrides: dict[str, object],
    field: str,
) -> None:
    _repository, matrix = synthetic_repository
    with pytest.raises(DetectionOptimizationError, match=field):
        optimization.train_candidate(
            matrix,
            EXPECTED_IDS[0],
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
            **overrides,
        )


def test_train_candidate_runs_full_preflight_before_trainer(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = synthetic_repository
    with pytest.raises(DetectionOptimizationError, match="dataset"):
        optimization.train_candidate(
            matrix,
            EXPECTED_IDS[0],
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )


@pytest.mark.parametrize("mismatch", ["weight_path", "metrics_path", "report"])
def test_train_candidate_rejects_fake_result_mismatch(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    mismatch: str,
) -> None:
    repository, matrix = complete_synthetic_repository

    def trainer(
        config: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        assert overwrite is False
        config.output_root.mkdir(parents=True)
        config.weight_path.write_bytes(b"candidate-weight")
        report = _training_report(config)
        config.metrics_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
        return experiment.TrainResult(
            repository / "wrong.pt" if mismatch == "weight_path" else config.weight_path,
            repository / "wrong.json" if mismatch == "metrics_path" else config.metrics_path,
            {**report, "split": "test"} if mismatch == "report" else report,
        )

    with pytest.raises(DetectionOptimizationError):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("split", "test"),
        ("model_id", "wrong"),
        ("sensor_type", "SAR"),
        ("process_version", "wrong"),
        ("dataset_version", "wrong"),
        ("seed", 1),
    ],
)
def test_train_candidate_rejects_report_identity_drift(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    field: str,
    value: object,
) -> None:
    _repository, matrix = complete_synthetic_repository

    def trainer(
        config: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        assert overwrite is False
        config.output_root.mkdir(parents=True)
        config.weight_path.write_bytes(b"candidate-weight")
        report = _training_report(config)
        report[field] = value
        config.metrics_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
        return experiment.TrainResult(config.weight_path, config.metrics_path, report)

    with pytest.raises(DetectionOptimizationError, match=field):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)


def test_train_candidate_rejects_missing_files_at_expected_result_paths(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository

    def trainer(
        config: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        assert overwrite is False
        return experiment.TrainResult(config.weight_path, config.metrics_path, {})

    with pytest.raises(DetectionOptimizationError, match="does not exist"):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)


def test_train_candidate_rejects_unexpected_new_artifact(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository

    def trainer(
        config: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        assert overwrite is False
        config.output_root.mkdir(parents=True)
        config.weight_path.write_bytes(b"candidate-weight")
        report = _training_report(config)
        config.metrics_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
        (config.output_root / "unexpected.bin").write_bytes(b"unexpected")
        return experiment.TrainResult(config.weight_path, config.metrics_path, report)

    with pytest.raises(DetectionOptimizationError, match="unexpected candidate artifacts"):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)


def test_train_candidate_rejects_formal_result_paths(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    formal = load_experiment_config(matrix.formal_configs["IR"])

    def trainer(
        _config: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        assert overwrite is False
        formal.output_root.mkdir(parents=True)
        formal.weight_path.write_bytes(b"formal")
        report = _training_report(formal)
        formal.metrics_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
        return experiment.TrainResult(formal.weight_path, formal.metrics_path, report)

    with pytest.raises(DetectionOptimizationError, match="formal"):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)


@pytest.mark.parametrize("artifact", ["output_root", "weight", "metrics"])
def test_train_candidate_rejects_preexisting_candidate_artifacts(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    artifact: str,
) -> None:
    _repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])
    if artifact == "output_root":
        config.output_root.mkdir(parents=True)
    elif artifact == "weight":
        config.output_root.mkdir(parents=True)
        config.weight_path.write_bytes(b"old")
    else:
        config.output_root.mkdir(parents=True)
        config.metrics_path.write_text("{}", encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match="existing artifact"):
        optimization.train_candidate(
            matrix,
            EXPECTED_IDS[0],
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )


def test_train_candidate_rejects_preexisting_exact_run_directory(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])
    (config.run_project / config.run_name).mkdir(parents=True)

    with pytest.raises(DetectionOptimizationError, match="existing run"):
        optimization.train_candidate(
            matrix,
            EXPECTED_IDS[0],
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )


def test_train_candidate_serializes_same_candidate_across_threads(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    config = build_candidate_config(matrix, candidate_id)
    run_directory = config.run_project / config.run_name
    lock_path = _candidate_lock_path(repository, candidate_id)
    trainer_entered = Event()
    release_trainer = Event()
    trainer_calls: list[str] = []
    results: list[experiment.TrainResult] = []
    failures: list[BaseException] = []

    def holding_trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        trainer_calls.append(candidate.model_id)
        result = _fake_candidate_training_result(candidate)
        trainer_entered.set()
        assert release_trainer.wait(timeout=30)
        ownership = json.loads(lock_path.read_text(encoding="utf-8"))
        assert ownership == {
            "pid": ownership["pid"],
            "candidate_id": candidate_id,
            "matrix_sha256": _sha256(matrix.source_path),
        }
        assert isinstance(ownership["pid"], int)
        return result

    def run_first() -> None:
        try:
            results.append(
                optimization.train_candidate(
                    matrix, candidate_id, trainer=holding_trainer
                )
            )
        except BaseException as exc:
            failures.append(exc)

    first = Thread(target=run_first, daemon=True)
    first.start()
    assert trainer_entered.wait(timeout=30)
    try:
        assert config.weight_path.is_file()
        assert config.metrics_path.is_file()
        assert run_directory.is_dir()

        with pytest.raises(
            DetectionOptimizationError,
            match=rf"locked.*{candidate_id}|{candidate_id}.*locked",
        ):
            optimization.train_candidate(
                matrix,
                candidate_id,
                trainer=lambda *_args, **_kwargs: pytest.fail(
                    "second trainer must not run"
                ),
            )

        assert config.weight_path.is_file()
        assert config.metrics_path.is_file()
        assert run_directory.is_dir()
    finally:
        release_trainer.set()
        first.join(timeout=30)

    assert not first.is_alive()
    assert failures == []
    assert len(results) == 1
    assert trainer_calls == [config.model_id]
    assert config.weight_path.is_file()
    assert config.metrics_path.is_file()
    assert run_directory.is_dir()
    assert not lock_path.exists()


def test_train_candidate_failure_releases_lock_and_allows_retry(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    config = build_candidate_config(matrix, candidate_id)
    run_directory = config.run_project / config.run_name
    lock_path = _candidate_lock_path(repository, candidate_id)

    def failing_trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        assert lock_path.is_file()
        return _fake_candidate_training_result(candidate, split="test")

    with pytest.raises(DetectionOptimizationError, match="split"):
        optimization.train_candidate(matrix, candidate_id, trainer=failing_trainer)

    assert not lock_path.exists()
    assert not config.output_root.exists()
    assert not run_directory.exists()

    def retry_trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        assert lock_path.is_file()
        return _fake_candidate_training_result(candidate)

    result = optimization.train_candidate(
        matrix, candidate_id, trainer=retry_trainer
    )

    assert result.metrics_path.is_file()
    assert not lock_path.exists()


def test_train_candidate_preexisting_lock_fails_closed_without_artifact_inspection(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    config = build_candidate_config(matrix, candidate_id)
    lock_path = _candidate_lock_path(repository, candidate_id)
    lock_path.parent.mkdir(parents=True)
    lock_contents = '{"pid":123,"candidate_id":"stale"}\n'
    lock_path.write_text(lock_contents, encoding="utf-8")
    config.output_root.mkdir(parents=True)
    sentinel = config.output_root / "owned-by-stale-process.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(
        DetectionOptimizationError,
        match=rf"locked.*{candidate_id}|{candidate_id}.*locked",
    ):
        optimization.train_candidate(
            matrix,
            candidate_id,
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )

    assert lock_path.read_text(encoding="utf-8") == lock_contents
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_train_candidate_existing_lock_precedes_override_validation(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text('{"pid":123}\n', encoding="utf-8")

    with pytest.raises(
        DetectionOptimizationError,
        match=rf"locked.*{candidate_id}|{candidate_id}.*locked",
    ):
        optimization.train_candidate(
            matrix,
            candidate_id,
            batch=0,
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )

    assert lock_path.is_file()


def test_train_candidate_symlink_lock_fails_closed_and_is_not_removed(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)
    lock_path.parent.mkdir(parents=True)
    target = repository / "outside-lock.json"
    target.write_text('{"owner":"external"}\n', encoding="utf-8")
    try:
        lock_path.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"file symlinks unavailable: {exc}")

    with pytest.raises(
        DetectionOptimizationError,
        match=rf"locked.*{candidate_id}|{candidate_id}.*locked",
    ):
        optimization.train_candidate(
            matrix,
            candidate_id,
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )

    assert lock_path.is_symlink()
    assert target.read_text(encoding="utf-8") == '{"owner":"external"}\n'


def test_train_candidate_symlink_lock_parent_fails_closed(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_parent = _candidate_lock_path(repository, candidate_id).parent
    outside = repository / "outside-lock-directory"
    outside.mkdir()
    lock_parent.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_parent.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")

    with pytest.raises(
        DetectionOptimizationError,
        match=rf"lock.*{candidate_id}|{candidate_id}.*lock",
    ):
        optimization.train_candidate(
            matrix,
            candidate_id,
            trainer=lambda *_args, **_kwargs: pytest.fail("trainer must not run"),
        )

    assert lock_parent.is_symlink()
    assert list(outside.iterdir()) == []


def test_train_candidate_different_candidates_use_independent_locks(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    first_id, second_id = EXPECTED_IDS[:2]
    first_entered = Event()
    release_first = Event()
    failures: list[BaseException] = []

    def holding_trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        result = _fake_candidate_training_result(candidate)
        first_entered.set()
        assert release_first.wait(timeout=30)
        return result

    def run_first() -> None:
        try:
            optimization.train_candidate(matrix, first_id, trainer=holding_trainer)
        except BaseException as exc:
            failures.append(exc)

    first = Thread(target=run_first, daemon=True)
    first.start()
    assert first_entered.wait(timeout=30)
    try:
        assert _candidate_lock_path(repository, first_id).is_file()

        second = optimization.train_candidate(
            matrix,
            second_id,
            trainer=lambda candidate, overwrite: _fake_candidate_training_result(
                candidate
            ),
        )

        assert second.metrics_path.is_file()
        assert not _candidate_lock_path(repository, second_id).exists()
        assert _candidate_lock_path(repository, first_id).is_file()
    finally:
        release_first.set()
        first.join(timeout=30)

    assert not first.is_alive()
    assert failures == []
    assert not _candidate_lock_path(repository, first_id).exists()


def test_train_candidate_lock_release_failure_preserves_primary_failure(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)

    def fail_quarantine(*_args: object, **_kwargs: object) -> Path:
        raise OSError("injected lock release failure")

    monkeypatch.setattr(
        optimization, "_quarantine_candidate_lock", fail_quarantine
    )

    with pytest.raises(DetectionOptimizationError) as exc_info:
        optimization.train_candidate(
            matrix,
            candidate_id,
            trainer=lambda candidate, overwrite: _fake_candidate_training_result(
                candidate, split="test"
            ),
        )

    assert "split" in str(exc_info.value)
    notes = getattr(exc_info.value, "__notes__", ())
    assert any("lock release" in note for note in notes)
    assert any("injected lock release failure" in note for note in notes)
    assert lock_path.is_file()
    lock_path.unlink()


def test_train_candidate_cleans_failed_dispatch_and_can_retry(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])
    run_directory = config.run_project / config.run_name

    with pytest.raises(DetectionOptimizationError, match="split"):
        optimization.train_candidate(
            matrix,
            EXPECTED_IDS[0],
            trainer=lambda candidate, overwrite: _fake_candidate_training_result(
                candidate, split="test"
            ),
        )

    assert not config.output_root.exists()
    assert not run_directory.exists()

    result = optimization.train_candidate(
        matrix,
        EXPECTED_IDS[0],
        trainer=lambda candidate, overwrite: _fake_candidate_training_result(candidate),
    )

    assert result.metrics_path.is_file()


def test_train_candidate_cleanup_never_touches_wrong_returned_path(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])
    run_directory = config.run_project / config.run_name
    arbitrary = repository / "arbitrary.pt"

    def trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        result = _fake_candidate_training_result(candidate)
        arbitrary.write_bytes(b"must-remain")
        return experiment.TrainResult(arbitrary, result.metrics_path, result.report)

    with pytest.raises(DetectionOptimizationError, match="weight_path"):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)

    assert arbitrary.read_bytes() == b"must-remain"
    assert not config.output_root.exists()
    assert not run_directory.exists()


def test_train_candidate_reports_original_and_cleanup_failure(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])
    run_directory = config.run_project / config.run_name
    original_rmtree = shutil.rmtree

    def failing_rmtree(path: object, *args: object, **kwargs: object) -> None:
        if Path(path) == config.output_root:
            raise OSError("injected output cleanup failure")
        original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", failing_rmtree)

    with pytest.raises(DetectionOptimizationError) as exc_info:
        optimization.train_candidate(
            matrix,
            EXPECTED_IDS[0],
            trainer=lambda candidate, overwrite: _fake_candidate_training_result(
                candidate, split="test"
            ),
        )

    assert "split" in str(exc_info.value)
    assert any(
        "injected output cleanup failure" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )
    assert config.output_root.exists()
    assert not run_directory.exists()


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, MemoryError])
def test_candidate_lock_initialization_preserves_control_flow_exceptions(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    expected = error_type("lock-init-stop")

    def interrupt_fsync(_descriptor: int) -> None:
        raise expected

    monkeypatch.setattr(optimization.os, "fsync", interrupt_fsync)

    with pytest.raises(error_type) as caught:
        optimization.train_candidate(matrix, candidate_id)

    assert caught.value is expected
    assert not _candidate_lock_path(repository, candidate_id).exists()


@pytest.mark.parametrize(
    "error_type", [KeyboardInterrupt, SystemExit, MemoryError, RuntimeError]
)
@pytest.mark.parametrize("close_fails", [False, True])
def test_candidate_lock_child_creation_failure_closes_parent_once(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
    close_fails: bool,
) -> None:
    repository, _matrix = synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)
    parent_marker = repository / "lock-parent-descriptor.bin"
    parent_marker.write_bytes(b"parent")
    original_open = optimization.os.open
    original_close = optimization.os.close
    original_fstat = optimization.os.fstat
    parent_descriptor = original_open(parent_marker, os.O_RDONLY)
    expected = error_type("injected child lock creation failure")
    close_calls: list[int] = []

    monkeypatch.setattr(
        optimization,
        "_open_candidate_lock_parent",
        lambda _lock_directory: parent_descriptor,
    )

    def fail_child_open(*_args: object, **_kwargs: object) -> int:
        raise expected

    def tracked_close(descriptor: int) -> None:
        close_calls.append(descriptor)
        original_close(descriptor)
        if close_fails:
            raise OSError("injected parent close failure")

    monkeypatch.setattr(optimization.os, "open", fail_child_open)
    monkeypatch.setattr(optimization.os, "close", tracked_close)

    try:
        with pytest.raises(error_type) as caught:
            optimization._acquire_candidate_lock(candidate_id, "0" * 64)

        assert caught.value is expected
        assert close_calls == [parent_descriptor]
        with pytest.raises(OSError):
            original_fstat(parent_descriptor)
        assert not lock_path.exists()
        assert not list(lock_path.parent.glob(f".{lock_path.name}.*.quarantine"))
        if close_fails:
            assert any(
                "injected parent close failure" in note
                for note in getattr(expected, "__notes__", ())
            )
    finally:
        try:
            original_close(parent_descriptor)
        except OSError:
            pass
        lock_path.unlink(missing_ok=True)


@pytest.mark.parametrize("failure_point", ["fstat", "json.dumps"])
@pytest.mark.parametrize(
    "error_type", [KeyboardInterrupt, SystemExit, MemoryError, RuntimeError, OSError]
)
def test_candidate_lock_post_open_failure_closes_and_removes_owned_lock(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
    error_type: type[BaseException],
) -> None:
    repository, _matrix = synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)
    expected = error_type(f"injected {failure_point} failure")
    descriptors: list[int] = []
    closed: list[int] = []
    original_fstat = optimization.os.fstat
    original_close = optimization.os.close
    original_dumps = optimization.json.dumps

    def tracked_fstat(descriptor: int) -> os.stat_result:
        if descriptor not in descriptors:
            descriptors.append(descriptor)
        if failure_point == "fstat":
            raise expected
        return original_fstat(descriptor)

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        original_close(descriptor)

    def failing_dumps(*args: object, **kwargs: object) -> str:
        if failure_point == "json.dumps":
            raise expected
        return original_dumps(*args, **kwargs)

    monkeypatch.setattr(optimization.os, "fstat", tracked_fstat)
    monkeypatch.setattr(optimization.os, "close", tracked_close)
    monkeypatch.setattr(optimization.json, "dumps", failing_dumps)

    try:
        with pytest.raises(error_type) as caught:
            optimization._acquire_candidate_lock(candidate_id, "0" * 64)

        assert caught.value is expected
        assert descriptors
        assert closed == [descriptors[0]]
        with pytest.raises(OSError):
            original_fstat(descriptors[0])
        assert not lock_path.exists()
    finally:
        if descriptors:
            try:
                original_close(descriptors[0])
            except OSError:
                pass
        lock_path.unlink(missing_ok=True)


def _install_lock_replacement_after_quarantine(
    monkeypatch: pytest.MonkeyPatch,
    lock_path: Path,
    replacement_bytes: bytes,
) -> None:
    def quarantine_with_replacement(
        path: Path, parent_descriptor: int | None
    ) -> Path:
        quarantine = path.with_name(f".{path.name}.race.quarantine")
        if parent_descriptor is None:
            os.rename(path, quarantine)
        else:
            os.rename(
                path.name,
                quarantine.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
        path.write_bytes(replacement_bytes)
        return quarantine

    monkeypatch.setattr(
        optimization,
        "_quarantine_candidate_lock",
        quarantine_with_replacement,
        raising=False,
    )


def test_candidate_lock_failed_acquisition_preserves_post_claim_replacement(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, _matrix = synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)
    replacement_bytes = b'{"pid":222,"candidate_id":"replacement"}\n'
    expected = RuntimeError("fail after lock creation")
    _install_lock_replacement_after_quarantine(
        monkeypatch, lock_path, replacement_bytes
    )
    monkeypatch.setattr(
        optimization.json,
        "dumps",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(expected),
    )

    try:
        with pytest.raises(RuntimeError) as caught:
            optimization._acquire_candidate_lock(candidate_id, "0" * 64)

        assert caught.value is expected
        assert lock_path.read_bytes() == replacement_bytes
        assert any(
            "ownership" in note or "replacement" in note
            for note in getattr(expected, "__notes__", ())
        )
    finally:
        lock_path.unlink(missing_ok=True)


def test_candidate_lock_release_preserves_post_claim_replacement_and_fails(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, _matrix = synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)
    replacement_bytes = b'{"pid":333,"candidate_id":"replacement"}\n'
    lock = optimization._acquire_candidate_lock(candidate_id, "0" * 64)
    _install_lock_replacement_after_quarantine(
        monkeypatch, lock_path, replacement_bytes
    )

    try:
        with pytest.raises(DetectionOptimizationError, match="ownership|replacement"):
            optimization._release_candidate_lock(lock)

        assert lock_path.read_bytes() == replacement_bytes
        with pytest.raises(OSError):
            os.fstat(lock.descriptor)
    finally:
        try:
            os.close(lock.descriptor)
        except OSError:
            pass
        lock_path.unlink(missing_ok=True)


def test_candidate_lock_quarantine_mismatch_is_restored_without_overwrite(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, _matrix = synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)
    mismatch_bytes = b'{"pid":444,"candidate_id":"mismatch"}\n'
    displaced_owned = lock_path.with_name(f".{lock_path.name}.owned")
    lock = optimization._acquire_candidate_lock(candidate_id, "0" * 64)

    def quarantine_then_substitute(
        path: Path, parent_descriptor: int | None
    ) -> Path:
        quarantine = path.with_name(f".{path.name}.mismatch.quarantine")
        if parent_descriptor is None:
            os.rename(path, quarantine)
            os.rename(quarantine, displaced_owned)
        else:
            os.rename(
                path.name,
                quarantine.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
            os.rename(
                quarantine.name,
                displaced_owned.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
        quarantine.write_bytes(mismatch_bytes)
        return quarantine

    monkeypatch.setattr(
        optimization,
        "_quarantine_candidate_lock",
        quarantine_then_substitute,
        raising=False,
    )

    try:
        with pytest.raises(DetectionOptimizationError, match="ownership|identity"):
            optimization._release_candidate_lock(lock)

        assert lock_path.read_bytes() == mismatch_bytes
        assert not list(lock_path.parent.glob("*.quarantine"))
    finally:
        try:
            os.close(lock.descriptor)
        except OSError:
            pass
        lock_path.unlink(missing_ok=True)
        displaced_owned.unlink(missing_ok=True)


def test_candidate_lock_success_leaves_no_public_or_quarantine_entry(
    synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, _matrix = synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    lock_path = _candidate_lock_path(repository, candidate_id)

    lock = optimization._acquire_candidate_lock(candidate_id, "0" * 64)
    optimization._release_candidate_lock(lock)

    assert not lock_path.exists()
    assert not list(lock_path.parent.glob(f".{lock_path.name}.*.quarantine"))


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, MemoryError])
def test_candidate_cleanup_preserves_control_flow_exceptions(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    expected = error_type("cleanup-stop")

    def interrupt_cleanup(*_args: object, **_kwargs: object) -> None:
        raise expected

    monkeypatch.setattr(optimization, "_cleanup_created_tree", interrupt_cleanup)

    with pytest.raises(error_type) as caught:
        optimization.train_candidate(
            matrix,
            candidate_id,
            trainer=lambda candidate, overwrite: _fake_candidate_training_result(
                candidate, split="test"
            ),
        )

    assert caught.value is expected
    assert not _candidate_lock_path(repository, candidate_id).exists()


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, MemoryError])
def test_candidate_lock_release_preserves_control_flow_exceptions(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    repository, matrix = complete_synthetic_repository
    candidate_id = EXPECTED_IDS[0]
    expected = error_type("release-stop")
    original_release = optimization._release_candidate_lock

    def release_then_interrupt(lock: optimization._CandidateLock) -> None:
        original_release(lock)
        raise expected

    monkeypatch.setattr(optimization, "_release_candidate_lock", release_then_interrupt)

    with pytest.raises(error_type) as caught:
        optimization.train_candidate(
            matrix,
            candidate_id,
            trainer=lambda candidate, overwrite: _fake_candidate_training_result(candidate),
        )

    assert caught.value is expected
    assert not _candidate_lock_path(repository, candidate_id).exists()


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, MemoryError])
def test_candidate_cleanup_failure_is_not_allowed_to_mask_control_flow_exception(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    _repository, matrix = complete_synthetic_repository
    expected = error_type("trainer-stop")

    def trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        candidate.output_root.mkdir(parents=True)
        raise expected

    monkeypatch.setattr(
        optimization,
        "_cleanup_created_tree",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("cleanup failed")),
    )

    with pytest.raises(error_type) as caught:
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)

    assert caught.value is expected
    assert any("cleanup failed" in note for note in getattr(expected, "__notes__", ()))


def test_train_candidate_rejects_lexical_result_alias(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])

    def trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        result = _fake_candidate_training_result(candidate)
        (candidate.output_root / "alias").mkdir()
        alias = candidate.output_root / "alias/../model.pt"
        return experiment.TrainResult(alias, result.metrics_path, result.report)

    with pytest.raises(DetectionOptimizationError, match="weight_path"):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)

    assert not config.output_root.exists()


@pytest.mark.parametrize("artifact", ["weight", "metrics"])
def test_train_candidate_rejects_symlinked_expected_result_artifact(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    artifact: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])
    outside = repository / f"outside-{artifact}.bin"

    def trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        run_directory = candidate.run_project / candidate.run_name
        (run_directory / "weights").mkdir(parents=True)
        candidate.output_root.mkdir(parents=True)
        if artifact == "weight":
            outside.write_bytes(b"external-weight")
            try:
                candidate.weight_path.symlink_to(outside)
            except OSError as exc:
                pytest.skip(f"file symlinks unavailable: {exc}")
            report = _training_report(candidate)
            candidate.metrics_path.write_text(
                json.dumps(report) + "\n", encoding="utf-8"
            )
        else:
            candidate.weight_path.write_bytes(b"candidate-weight")
            report = _training_report(candidate)
            outside.write_text(json.dumps(report) + "\n", encoding="utf-8")
            try:
                candidate.metrics_path.symlink_to(outside)
            except OSError as exc:
                pytest.skip(f"file symlinks unavailable: {exc}")
        return experiment.TrainResult(
            candidate.weight_path, candidate.metrics_path, report
        )

    with pytest.raises(DetectionOptimizationError, match="link|reparse|cleanup"):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)

    assert outside.exists()
    assert outside.read_bytes()


def test_train_candidate_cleanup_refuses_reparsed_output_root(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    config = build_candidate_config(matrix, EXPECTED_IDS[0])
    outside = repository / "outside-output"
    outside.mkdir()

    def trainer(
        candidate: experiment.DetectionExperimentConfig, *, overwrite: bool
    ) -> experiment.TrainResult:
        candidate.output_root.parent.mkdir(parents=True)
        try:
            candidate.output_root.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlinks unavailable: {exc}")
        candidate.weight_path.write_bytes(b"external-weight")
        report = _training_report(candidate)
        candidate.metrics_path.write_text(
            json.dumps({**report, "split": "test"}) + "\n", encoding="utf-8"
        )
        run_directory = candidate.run_project / candidate.run_name
        run_directory.mkdir(parents=True)
        return experiment.TrainResult(
            candidate.weight_path,
            candidate.metrics_path,
            {**report, "split": "test"},
        )

    with pytest.raises(DetectionOptimizationError, match="cleanup.*link|link.*cleanup"):
        optimization.train_candidate(matrix, EXPECTED_IDS[0], trainer=trainer)

    assert (outside / "model.pt").read_bytes() == b"external-weight"
    assert config.output_root.is_symlink()


def test_compare_candidates_ranks_per_sensor_and_applies_exact_threshold(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    plan, _configs = _write_complete_comparison_artifacts(matrix)

    report = optimization.compare_candidates(matrix)

    assert report["status"] == "candidate_comparison_complete"
    assert report["matrix_sha256"] == plan["matrix_sha256"]
    assert report["selection_split"] == "val"
    assert report["test_used"] is False
    assert report["test_integrity_checked"] is True
    assert report["registry_mutated"] is False
    assert report["pipeline_mutated"] is False
    assert [item["candidate_id"] for item in report["rankings"]["IR"]] == [
        "det_ir_raw_e100_candidate",
        "det_ir_raw_e50_candidate",
    ]
    assert report["rankings"]["IR"][0]["map50_gain"] == pytest.approx(0.005)
    assert report["rankings"]["IR"][0]["eligible_for_promotion_review"] is True
    assert report["rankings"]["IR"][1]["eligible_for_promotion_review"] is False
    assert report["rankings"]["IR"][0]["execution"] == {
        "device": "0",
        "batch": 8,
        "workers": 4,
    }
    assert report["rankings"]["IR"][0]["dataset_evidence"] == (
        _candidate_plan_entry(plan, "det_ir_raw_e100_candidate")["dataset_evidence"]
    )
    json.dumps(report, allow_nan=False)


def test_compare_candidates_uses_exact_decimal_threshold_and_stable_gain(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    formal = configs["IR"]
    baseline_report = json.loads(formal.metrics_path.read_text(encoding="utf-8"))
    baseline_report["metrics"]["map50"] = 0.810
    formal.metrics_path.write_text(json.dumps(baseline_report) + "\n", encoding="utf-8")
    candidate = configs["det_ir_raw_e100_candidate"]
    candidate_report = json.loads(candidate.metrics_path.read_text(encoding="utf-8"))
    candidate_report["metrics"]["map50"] = 0.815
    candidate.metrics_path.write_text(json.dumps(candidate_report) + "\n", encoding="utf-8")

    report = optimization.compare_candidates(matrix)
    ranked = next(
        item
        for item in report["rankings"]["IR"]
        if item["candidate_id"] == "det_ir_raw_e100_candidate"
    )

    assert ranked["map50_gain"] == 0.005
    assert ranked["eligible_for_promotion_review"] is True


def test_compare_candidates_rejects_gain_just_below_decimal_threshold(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    formal = configs["IR"]
    baseline_report = json.loads(formal.metrics_path.read_text(encoding="utf-8"))
    baseline_report["metrics"]["map50"] = 0.810
    formal.metrics_path.write_text(json.dumps(baseline_report) + "\n", encoding="utf-8")
    candidate = configs["det_ir_raw_e100_candidate"]
    candidate_report = json.loads(candidate.metrics_path.read_text(encoding="utf-8"))
    candidate_report["metrics"]["map50"] = 0.814999
    candidate.metrics_path.write_text(json.dumps(candidate_report) + "\n", encoding="utf-8")

    report = optimization.compare_candidates(matrix)
    ranked = next(
        item
        for item in report["rankings"]["IR"]
        if item["candidate_id"] == "det_ir_raw_e100_candidate"
    )

    assert ranked["map50_gain"] == 0.004999
    assert ranked["eligible_for_promotion_review"] is False


def test_compare_candidates_preserves_serialized_decimal_below_threshold(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    formal = configs["IR"]
    formal_source = formal.metrics_path.read_text(encoding="utf-8")
    formal.metrics_path.write_text(
        formal_source.replace(
            '"map50": 0.8', '"map50": 0.810000000000000000000', 1
        ),
        encoding="utf-8",
    )
    candidate = configs["det_ir_raw_e100_candidate"]
    candidate_source = candidate.metrics_path.read_text(encoding="utf-8")
    candidate.metrics_path.write_text(
        candidate_source.replace(
            '"map50": 0.805', '"map50": 0.814999999999999999999', 1
        ),
        encoding="utf-8",
    )

    report = optimization.compare_candidates(matrix)
    ranked = next(
        item
        for item in report["rankings"]["IR"]
        if item["candidate_id"] == "det_ir_raw_e100_candidate"
    )

    assert ranked["eligible_for_promotion_review"] is False
    assert json.dumps(report, allow_nan=False)


def test_strict_json_parser_preserves_decimal_text(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text(
        '{"value":0.814999999999999999999}\n', encoding="utf-8"
    )

    report = optimization._load_strict_json(path)

    assert report["value"] == Decimal("0.814999999999999999999")
    assert type(report["value"]) is Decimal


def test_compare_preflight_never_decodes_test_images(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _repository, matrix = complete_synthetic_repository
    _write_complete_comparison_artifacts(matrix)
    original_open = optimization.Image.open
    decoded_splits: set[str] = set()

    def guarded_open(path: object, *args: object, **kwargs: object) -> object:
        candidate = Path(path)  # type: ignore[arg-type]
        if "test" in candidate.parts:
            pytest.fail(f"test image decoded during comparison preflight: {candidate}")
        decoded_splits.update(set(candidate.parts) & {"train", "val"})
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(optimization.Image, "open", guarded_open)

    report = optimization.compare_candidates(matrix)

    assert report["test_used"] is False
    assert decoded_splits == {"train", "val"}


def test_compare_candidates_uses_candidate_id_as_ascending_final_tie_break(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    plan, configs = _write_complete_comparison_artifacts(matrix)
    tied = {"precision": 0.8, "recall": 0.7, "map50": 0.81, "map50_95": 0.6}
    for candidate_id in EXPECTED_IDS[:2]:
        config = configs[candidate_id]
        block = json.loads(config.metrics_path.read_text(encoding="utf-8"))["optimization"]
        report = _training_report(config, metrics=tied, optimization_block=block)
        config.metrics_path.write_text(json.dumps(report) + "\n", encoding="utf-8")

    result = optimization.compare_candidates(matrix)

    assert [item["candidate_id"] for item in result["rankings"]["IR"]] == sorted(
        EXPECTED_IDS[:2]
    )
    assert plan["selection_split"] == "val"


@pytest.mark.parametrize(
    ("target", "mutation", "message"),
    [
        ("candidate", lambda r: r.update(split="test"), "split"),
        ("candidate", lambda r: r.update(model_id="wrong"), "model_id"),
        ("candidate", lambda r: r.update(sensor_type="SAR"), "sensor_type"),
        ("candidate", lambda r: r.update(process_version="wrong"), "process_version"),
        ("candidate", lambda r: r.update(seed=1), "seed"),
        ("candidate", lambda r: r.update(dataset_version="wrong"), "dataset_version"),
        ("candidate", lambda r: r.update(model_version="wrong"), "model_version"),
        ("candidate", lambda r: r.update(native_image_size=[1, 1]), "native_image_size"),
        ("candidate", lambda r: r.update(model_input_size=[1, 1]), "model_input_size"),
        ("formal", lambda r: r.update(split="test"), "split"),
        ("formal", lambda r: r.update(detector_id="wrong"), "detector_id"),
        ("formal", lambda r: r.update(process_version="denoise_light"), "process_version"),
    ],
)
def test_compare_candidates_rejects_report_identity_drift(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    target: str,
    mutation: object,
    message: str,
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    config = configs[EXPECTED_IDS[0] if target == "candidate" else "IR"]
    report = json.loads(config.metrics_path.read_text(encoding="utf-8"))
    mutation(report)  # type: ignore[operator]
    config.metrics_path.write_text(json.dumps(report) + "\n", encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match=message):
        optimization.compare_candidates(matrix)


@pytest.mark.parametrize("missing", ["candidate_metrics", "candidate_weight", "baseline_metrics", "baseline_weight"])
def test_compare_candidates_requires_complete_candidate_and_baseline_artifacts(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    missing: str,
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    paths = {
        "candidate_metrics": configs[EXPECTED_IDS[0]].metrics_path,
        "candidate_weight": configs[EXPECTED_IDS[0]].weight_path,
        "baseline_metrics": configs["IR"].metrics_path,
        "baseline_weight": configs["IR"].weight_path,
    }
    paths[missing].unlink()

    with pytest.raises(DetectionOptimizationError, match="does not exist"):
        optimization.compare_candidates(matrix)


@pytest.mark.parametrize(
    ("bad_json", "message"),
    [
        ('{"split":"val","split":"val"}', "duplicate"),
        ('{"nested":{"":1}}', "non-empty"),
        ('{"nested":{"value":NaN}}', "constant"),
        ('{"nested":{"value":Infinity}}', "constant"),
        ('{"nested":{"value":-Infinity}}', "constant"),
    ],
)
def test_compare_candidates_rejects_non_strict_json(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    bad_json: str,
    message: str,
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    configs[EXPECTED_IDS[0]].metrics_path.write_text(bad_json, encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match=message):
        optimization.compare_candidates(matrix)


@pytest.mark.parametrize(
    "nonfinite",
    [math.inf, Decimal("NaN"), Decimal("Infinity")],
)
def test_compare_candidates_rejects_nested_nonfinite_values_after_parsing(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    monkeypatch: pytest.MonkeyPatch,
    nonfinite: object,
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, _configs = _write_complete_comparison_artifacts(matrix)
    original = optimization._load_strict_json

    def poisoned(path: Path) -> dict[str, object]:
        report = original(path)
        if "optimization" in report:
            report["nested"] = {"value": nonfinite}
        return report

    monkeypatch.setattr(optimization, "_load_strict_json", poisoned)
    with pytest.raises(DetectionOptimizationError, match="finite"):
        optimization.compare_candidates(matrix)


@pytest.mark.parametrize(
    ("drift", "message"),
    [
        ("candidate_config", "config_sha256"),
        ("formal_config", "config_sha256"),
        ("base_manifest", "base_split_manifest_sha256"),
        ("candidate_weight", "weight_sha256"),
        ("formal_weight", "weight_sha256"),
        ("optimization_candidate", "candidate_id"),
        ("optimization_matrix", "matrix_sha256"),
        ("optimization_split", "selection_split"),
        ("optimization_test", "test_used"),
        ("optimization_test_integer", "test_used"),
        ("optimization_integrity_integer", "test_integrity_checked"),
        ("optimization_execution", "effective_execution"),
        ("optimization_evidence", "dataset_evidence"),
    ],
)
def test_compare_candidates_rejects_provenance_drift(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
    drift: str,
    message: str,
) -> None:
    repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    candidate = configs[EXPECTED_IDS[0]]
    formal = configs["IR"]
    report_path = candidate.metrics_path
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if drift == "candidate_config":
        report["provenance"]["config_sha256"] = "0" * 64
    elif drift == "formal_config":
        report_path = formal.metrics_path
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["provenance"]["config_sha256"] = "0" * 64
    elif drift == "base_manifest":
        report["provenance"]["base_split_manifest_sha256"] = "0" * 64
    elif drift == "candidate_weight":
        candidate.weight_path.write_bytes(b"changed")
    elif drift == "formal_weight":
        formal.weight_path.write_bytes(b"changed")
    elif drift == "optimization_candidate":
        report["optimization"]["candidate_id"] = "wrong"
    elif drift == "optimization_matrix":
        report["optimization"]["matrix_sha256"] = "0" * 64
    elif drift == "optimization_split":
        report["optimization"]["selection_split"] = "test"
    elif drift == "optimization_test":
        report["optimization"]["test_used"] = True
    elif drift == "optimization_test_integer":
        report["optimization"]["test_used"] = 0
    elif drift == "optimization_integrity_integer":
        report["optimization"]["test_integrity_checked"] = 1
    elif drift == "optimization_execution":
        report["optimization"]["effective_execution"]["batch"] = 0
    else:
        report["optimization"]["dataset_evidence"]["sample_count"] = 1
    if drift not in {"candidate_weight", "formal_weight"}:
        report_path.write_text(json.dumps(report) + "\n", encoding="utf-8")

    with pytest.raises(DetectionOptimizationError, match=message):
        optimization.compare_candidates(matrix)
    assert repository.exists()


def test_compare_candidates_allows_processed_metadata_byte_drift_with_matching_content(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    _repository, matrix = complete_synthetic_repository
    _plan, configs = _write_complete_comparison_artifacts(matrix)
    candidate = configs["det_sar_denoise_light_e50_candidate"]
    report = json.loads(candidate.metrics_path.read_text(encoding="utf-8"))
    evidence = report["optimization"]["dataset_evidence"]
    evidence["augmentation_report_sha256"] = (
        "e35434ef33968048f81a48d84bebcb3b1d97f326acac85778b8014731ea1b057"
    )
    evidence["split_manifest_json_sha256"] = (
        "b57b5c5ccd80e4fe38ff9fb72e0d803843610527bdb4aafb0d0837ecbbb5bb8a"
    )
    candidate.metrics_path.write_text(
        json.dumps(report, allow_nan=False) + "\n", encoding="utf-8"
    )

    comparison = optimization.compare_candidates(matrix)

    ranked = comparison["rankings"]["SAR"][0]
    assert ranked["candidate_id"] == "det_sar_denoise_light_e50_candidate"
    assert ranked["metadata_hash_compatibility"] == {
        "status": "approved_legacy_metadata_hashes",
        "drifted_keys": [
            "augmentation_report_sha256",
            "split_manifest_json_sha256",
        ],
    }


def test_compare_candidates_recomputes_preflight_before_reading_metrics(
    complete_synthetic_repository: tuple[Path, optimization.OptimizationMatrix],
) -> None:
    repository, matrix = complete_synthetic_repository
    _write_complete_comparison_artifacts(matrix)
    (repository / "artifacts/yolo_dataset/views/ir/val.txt").write_text(
        "", encoding="utf-8"
    )

    with pytest.raises(DetectionOptimizationError, match="val"):
        optimization.compare_candidates(matrix)


def test_new_operations_do_not_import_or_call_forbidden_surfaces() -> None:
    source = Path(optimization.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "evaluate_detector",
        "detection.evaluate",
        "model_registry",
        "Pipeline",
        "export_detector_onnx",
        "deployment",
    ):
        assert forbidden not in source


def _read_cli_stdout(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    output = capsys.readouterr().out
    assert output.endswith("\n")
    assert output.count("\n") == 1

    def reject_constant(value: str) -> object:
        pytest.fail(f"non-standard JSON constant in CLI output: {value}")

    parsed = json.loads(output, parse_constant=reject_constant)
    assert isinstance(parsed, dict)
    return parsed


def _configure_cli_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, object, list[Path]]:
    repository = tmp_path / "repository"
    (repository / "artifacts").mkdir(parents=True)
    matrix = object()
    loaded: list[Path] = []

    def load(path: Path) -> object:
        loaded.append(path)
        return matrix

    monkeypatch.setattr(optimization_cli, "REPOSITORY_ROOT", repository)
    monkeypatch.setattr(optimization_cli, "load_optimization_matrix", load)
    return repository, matrix, loaded


def test_cli_plan_loads_once_dispatches_and_writes_strict_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, matrix, loaded = _configure_cli_repository(tmp_path, monkeypatch)
    summary = {"selection_split": "val", "test_access": False, "name": "检测"}
    calls: list[tuple[object, bool]] = []

    def build(value: object, *, require_datasets: bool) -> dict[str, object]:
        calls.append((value, require_datasets))
        return summary

    monkeypatch.setattr(optimization_cli, "build_execution_plan", build)

    result = optimization_cli.main(
        [
            "plan",
            "--matrix",
            "matrix.yaml",
            "--output",
            "artifacts/experiments/detection_optimization_v1/plan.json",
            "--skip-dataset-check",
        ]
    )

    assert result == 0
    assert loaded == [Path("matrix.yaml")]
    assert calls == [(matrix, False)]
    output = repository / "artifacts/experiments/detection_optimization_v1/plan.json"
    assert json.loads(output.read_text(encoding="utf-8")) == summary
    assert output.read_text(encoding="utf-8").startswith("{\n  ")
    assert _read_cli_stdout(capsys) == {
        "ok": True,
        "operation": "plan",
        "output": "artifacts/experiments/detection_optimization_v1/plan.json",
        "summary": summary,
    }


def test_cli_train_forwards_optional_overrides_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, matrix, loaded = _configure_cli_repository(tmp_path, monkeypatch)
    calls: list[tuple[object, str, dict[str, object]]] = []
    effective = {"device": "1", "batch": 4, "workers": 2}

    def train(value: object, candidate_id: str, **kwargs: object) -> object:
        calls.append((value, candidate_id, kwargs))
        return SimpleNamespace(
            weight_path=repository / "artifacts/candidate/model.pt",
            metrics_path=repository / "artifacts/candidate/metrics.json",
            report={"optimization": {"effective_execution": effective}},
        )

    monkeypatch.setattr(optimization_cli, "train_candidate", train)

    result = optimization_cli.main(
        [
            "train",
            "--matrix",
            "matrix.yaml",
            "--candidate",
            "det_ir_raw_e50_candidate",
            "--device",
            "1",
            "--batch",
            "4",
            "--workers",
            "2",
        ]
    )

    assert result == 0
    assert loaded == [Path("matrix.yaml")]
    assert calls == [
        (
            matrix,
            "det_ir_raw_e50_candidate",
            {"device": "1", "batch": 4, "workers": 2},
        )
    ]
    assert _read_cli_stdout(capsys) == {
        "ok": True,
        "operation": "train",
        "candidate_id": "det_ir_raw_e50_candidate",
        "weight_path": "artifacts/candidate/model.pt",
        "metrics_path": "artifacts/candidate/metrics.json",
        "selection_split": "val",
        "test_used": False,
        "effective_execution": effective,
    }


def test_cli_train_forwards_omitted_overrides_as_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    calls: list[dict[str, object]] = []

    def train(_matrix: object, _candidate: str, **kwargs: object) -> object:
        calls.append(kwargs)
        return SimpleNamespace(
            weight_path=repository / "artifacts/candidate/model.pt",
            metrics_path=repository / "artifacts/candidate/metrics.json",
            report={
                "optimization": {
                    "effective_execution": {
                        "device": "0",
                        "batch": 8,
                        "workers": 4,
                    }
                }
            },
        )

    monkeypatch.setattr(optimization_cli, "train_candidate", train)
    assert optimization_cli.main(
        ["train", "--matrix", "matrix.yaml", "--candidate", EXPECTED_IDS[0]]
    ) == 0
    assert calls == [{"device": None, "batch": None, "workers": None}]
    assert _read_cli_stdout(capsys)["ok"] is True


def test_cli_train_has_no_overwrite_flag() -> None:
    with pytest.raises(SystemExit):
        optimization_cli.main(
            [
                "train",
                "--matrix",
                "matrix.yaml",
                "--candidate",
                EXPECTED_IDS[0],
                "--overwrite-artifacts",
            ]
        )


def test_cli_compare_loads_once_dispatches_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, matrix, loaded = _configure_cli_repository(tmp_path, monkeypatch)
    summary = {"selection_split": "val", "test_used": False, "rankings": {}}
    calls: list[object] = []

    def compare(value: object) -> dict[str, object]:
        calls.append(value)
        return summary

    monkeypatch.setattr(optimization_cli, "compare_candidates", compare)
    result = optimization_cli.main(
        [
            "compare",
            "--matrix",
            "matrix.yaml",
            "--output",
            "artifacts/experiments/detection_optimization_v1/leaderboard.json",
        ]
    )

    assert result == 0
    assert loaded == [Path("matrix.yaml")]
    assert calls == [matrix]
    assert _read_cli_stdout(capsys)["summary"] == summary


@pytest.mark.parametrize("operation", ["plan", "compare"])
def test_cli_rejects_existing_report_without_overwrite_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    operation: str,
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / f"{operation}.json"
    output.parent.mkdir(parents=True)
    output.write_text("old\n", encoding="utf-8")
    called = False

    def forbidden(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan" if operation == "plan" else "compare_candidates",
        forbidden,
    )
    result = optimization_cli.main(
        [operation, "--matrix", "matrix.yaml", "--output", str(output)]
    )

    assert result == 2
    assert called is False
    assert output.read_text(encoding="utf-8") == "old\n"
    payload = _read_cli_stdout(capsys)
    assert payload["ok"] is False
    assert payload["operation"] == operation
    assert "existing report" in str(payload["error"])


@pytest.mark.parametrize("operation", ["plan", "compare"])
def test_cli_overwrite_atomically_replaces_only_the_exact_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    operation: str,
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / f"{operation}.json"
    output.parent.mkdir(parents=True)
    output.write_text('{"old":true}\n', encoding="utf-8")
    summary = {"operation_result": operation}
    operation_name = (
        "build_execution_plan" if operation == "plan" else "compare_candidates"
    )
    monkeypatch.setattr(
        optimization_cli,
        operation_name,
        (lambda *_args, **_kwargs: summary),
    )
    original_replace = optimization_cli._replace_entry
    replacements: list[tuple[str, str]] = []

    def replace(
        guard: object,
        source: str,
        target: str,
        source_handle: int | None,
        *,
        replace_existing: bool,
    ) -> None:
        replacements.append((source, target))
        assert source.endswith(".tmp")
        assert target == output.name
        assert replace_existing is True
        assert json.loads(output.read_text(encoding="utf-8")) == {"old": True}
        backups = list(output.parent.glob(f".{output.name}.*.bak"))
        assert len(backups) == 1
        original_replace(
            guard,
            source,
            target,
            source_handle,
            replace_existing=replace_existing,
        )

    monkeypatch.setattr(optimization_cli, "_replace_entry", replace)
    result = optimization_cli.main(
        [
            operation,
            "--matrix",
            "matrix.yaml",
            "--output",
            str(output),
            "--overwrite-artifacts",
        ]
    )

    assert result == 0
    assert len(replacements) == 1
    assert json.loads(output.read_text(encoding="utf-8")) == summary
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))
    assert _read_cli_stdout(capsys)["ok"] is True


@pytest.mark.parametrize(
    "requested",
    [
        "../outside.json",
        "artifacts/../outside.json",
        "artifacts",
    ],
)
def test_cli_rejects_output_outside_strict_artifacts_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    requested: str,
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    called = False

    def build(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(optimization_cli, "build_execution_plan", build)
    result = optimization_cli.main(
        ["plan", "--matrix", "matrix.yaml", "--output", requested]
    )

    assert result == 2
    assert called is False
    assert _read_cli_stdout(capsys)["ok"] is False


def test_cli_rejects_absolute_output_outside_repository_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    outside = tmp_path / "outside.json"
    monkeypatch.setattr(
        optimization_cli, "compare_candidates", lambda _matrix: {"bad": True}
    )
    result = optimization_cli.main(
        ["compare", "--matrix", "matrix.yaml", "--output", str(outside)]
    )
    assert result == 2
    assert not outside.exists()
    assert _read_cli_stdout(capsys)["ok"] is False


def test_cli_rejects_symlinked_output_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_parent = repository / REPORT_ROOT / "linked"
    linked_parent.parent.mkdir(parents=True)
    try:
        linked_parent.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"bad": True},
    )

    result = optimization_cli.main(
        ["plan", "--matrix", "matrix.yaml", "--output", str(linked_parent / "x.json")]
    )

    assert result == 2
    assert not (outside / "x.json").exists()
    assert _read_cli_stdout(capsys)["ok"] is False


@pytest.mark.parametrize("existing_kind", ["directory", "special"])
def test_cli_rejects_directory_and_special_file_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    existing_kind: str,
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "report.json"
    output.parent.mkdir(parents=True)
    if existing_kind == "directory":
        output.mkdir()
    else:
        original_lstat = optimization_cli._lstat_if_exists

        def lstat(path: Path) -> object:
            if path == output:
                return SimpleNamespace(st_mode=stat.S_IFIFO, st_file_attributes=0)
            return original_lstat(path)

        monkeypatch.setattr(optimization_cli, "_lstat_if_exists", lstat)
    monkeypatch.setattr(
        optimization_cli, "compare_candidates", lambda _matrix: {"bad": True}
    )

    result = optimization_cli.main(
        [
            "compare",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(output),
            "--overwrite-artifacts",
        ]
    )

    assert result == 2
    assert _read_cli_stdout(capsys)["ok"] is False


def test_cli_reports_non_utf8_operation_failure_as_strict_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    monkeypatch.setattr(optimization_cli, "REPOSITORY_ROOT", repository)

    def fail(_path: Path) -> object:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(optimization_cli, "load_optimization_matrix", fail)
    result = optimization_cli.main(
        [
            "plan",
            "--matrix",
            "bad.yaml",
            "--output",
            "artifacts/report.json",
        ]
    )
    assert result == 2
    payload = _read_cli_stdout(capsys)
    assert payload["ok"] is False
    assert payload["operation"] == "plan"


def test_cli_json_write_failure_cleans_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "plan.json"
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    monkeypatch.setattr(
        optimization_cli,
        "_replace_entry",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("promotion failed")
        ),
    )

    result = optimization_cli.main(
        ["plan", "--matrix", "matrix.yaml", "--output", str(output)]
    )

    assert result == 2
    assert not output.exists()
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))
    assert "promotion failed" in str(_read_cli_stdout(capsys)["error"])


def test_cli_rejects_nan_without_writing_nonstandard_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "report.json"
    monkeypatch.setattr(
        optimization_cli,
        "compare_candidates",
        lambda _matrix: {"map50": math.nan},
    )

    result = optimization_cli.main(
        ["compare", "--matrix", "matrix.yaml", "--output", str(output)]
    )

    assert result == 2
    assert not output.exists()
    payload = _read_cli_stdout(capsys)
    assert payload["ok"] is False


@pytest.mark.parametrize(
    "failure",
    [
        DetectionOptimizationError("contract failure"),
        OSError("filesystem failure"),
        yaml.YAMLError("yaml failure"),
        json.JSONDecodeError("json failure", "x", 0),
        ValueError("value failure"),
    ],
)
def test_cli_handles_expected_operation_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: Exception,
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)

    def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise failure

    monkeypatch.setattr(optimization_cli, "build_execution_plan", fail)
    result = optimization_cli.main(
        ["plan", "--matrix", "matrix.yaml", "--output", str(REPORT_ROOT / "report.json")]
    )
    assert result == 2
    payload = _read_cli_stdout(capsys)
    assert payload == {
        "ok": False,
        "operation": "plan",
        "error": str(failure),
    }


def test_cli_does_not_hide_unexpected_programming_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)

    def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise RuntimeError("bug")

    monkeypatch.setattr(optimization_cli, "compare_candidates", fail)
    with pytest.raises(RuntimeError, match="bug"):
        optimization_cli.main(
            [
                "compare",
                "--matrix",
                "matrix.yaml",
                "--output",
                str(REPORT_ROOT / "report.json"),
            ]
        )
    assert capsys.readouterr().out == ""


def test_cli_does_not_import_forbidden_evaluation_or_deployment_surfaces() -> None:
    source = Path(optimization_cli.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "detection.evaluate",
        "model_registry",
        "Pipeline",
        "export_detector_onnx",
        "deployment",
    ):
        assert forbidden not in source


@pytest.mark.parametrize(
    "requested",
    [
        "artifacts/models/detection/det_ir_v1/model.pt",
        "artifacts/models/detection_candidates/candidate/metrics.json",
        "artifacts/yolo_dataset/report.json",
        "artifacts/yolo_dataset_denoise_light/report.json",
        "artifacts/deployment/report.json",
        "artifacts/optimization_locks/candidate.lock",
        "docs/report.json",
        "report.json",
        "artifacts/experiments/detection_optimization_v1",
        "artifacts/experiments/detection_optimization_v1/../escaped.json",
        "artifacts/experiments/detection_optimization_v1/report.txt",
    ],
)
def test_cli_rejects_every_output_outside_json_reports_below_exact_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    requested: str,
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    called = False

    def build(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {"bad": True}

    monkeypatch.setattr(optimization_cli, "build_execution_plan", build)
    result = optimization_cli.main(
        [
            "plan",
            "--matrix",
            "matrix.yaml",
            "--output",
            requested,
            "--overwrite-artifacts",
        ]
    )

    assert result == 2
    assert called is False
    assert _read_cli_stdout(capsys)["ok"] is False


def test_cli_overwrite_cannot_change_formal_model_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    sentinel = repository / "artifacts/models/detection/det_ir_v1/model.pt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"formal-model-sentinel")
    called = False

    def build(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {"would_overwrite": True}

    monkeypatch.setattr(optimization_cli, "build_execution_plan", build)
    result = optimization_cli.main(
        [
            "plan",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(sentinel),
            "--overwrite-artifacts",
        ]
    )

    assert result == 2
    assert called is False
    assert sentinel.read_bytes() == b"formal-model-sentinel"
    assert _read_cli_stdout(capsys)["ok"] is False


def test_cli_does_not_create_missing_parents_outside_exact_report_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    forbidden_parent = repository / "artifacts/models/new/reports"
    monkeypatch.setattr(
        optimization_cli,
        "compare_candidates",
        lambda _matrix: {"bad": True},
    )
    result = optimization_cli.main(
        [
            "compare",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(forbidden_parent / "report.json"),
        ]
    )

    assert result == 2
    assert not forbidden_parent.exists()
    assert _read_cli_stdout(capsys)["ok"] is False


@pytest.mark.parametrize("operation", ["plan", "train", "compare"])
def test_cli_streams_dispatched_operation_stdout_to_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    operation: str,
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)

    def noisy(*_args: object, **_kwargs: object) -> object:
        print(f"{operation} progress one")
        print(f"{operation} progress two")
        if operation == "train":
            return SimpleNamespace(
                weight_path=repository / "artifacts/candidate/model.pt",
                metrics_path=repository / "artifacts/candidate/metrics.json",
                report={
                    "optimization": {
                        "effective_execution": {
                            "device": "0",
                            "batch": 8,
                            "workers": 4,
                        }
                    }
                },
            )
        return {"selection_split": "val", "test_used": False}

    monkeypatch.setattr(optimization_cli, "build_execution_plan", noisy)
    monkeypatch.setattr(optimization_cli, "train_candidate", noisy)
    monkeypatch.setattr(optimization_cli, "compare_candidates", noisy)
    args = [operation, "--matrix", "matrix.yaml"]
    if operation == "train":
        args.extend(["--candidate", EXPECTED_IDS[0]])
    else:
        args.extend(["--output", str(REPORT_ROOT / f"noisy_{operation}.json")])

    assert optimization_cli.main(args) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert captured.out.count("\n") == 1
    assert captured.err == (
        f"{operation} progress one\n{operation} progress two\n"
    )


@pytest.mark.parametrize("separator", ["native", "posix"])
def test_cli_error_replaces_repository_root_variants_with_dot_posix_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    separator: str,
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    internal = repository / "artifacts/models/detection_candidates/candidate/metrics.json"
    shown = str(internal) if separator == "native" else internal.as_posix()

    def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise DetectionOptimizationError(f"candidate metrics_path is invalid: {shown}")

    monkeypatch.setattr(optimization_cli, "compare_candidates", fail)
    result = optimization_cli.main(
        [
            "compare",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(REPORT_ROOT / "report.json"),
        ]
    )

    assert result == 2
    error = str(_read_cli_stdout(capsys)["error"])
    assert str(repository) not in error
    assert repository.as_posix() not in error
    assert "./artifacts/models/detection_candidates/candidate/metrics.json" in error


def test_cli_error_hides_external_absolute_input_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    external = tmp_path / "private/operator/matrix.yaml"
    monkeypatch.setattr(optimization_cli, "REPOSITORY_ROOT", repository)

    def fail(path: Path) -> object:
        raise OSError(f"cannot read matrix_path: {path}")

    monkeypatch.setattr(optimization_cli, "load_optimization_matrix", fail)
    result = optimization_cli.main(
        [
            "plan",
            "--matrix",
            str(external),
            "--output",
            str(REPORT_ROOT / "plan.json"),
        ]
    )

    assert result == 2
    error = str(_read_cli_stdout(capsys)["error"])
    assert str(tmp_path) not in error
    assert tmp_path.as_posix() not in error
    assert "<external-path>/matrix.yaml" in error


def test_cli_success_hides_external_training_result_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    external = tmp_path / "private/operator"

    def train(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(
            weight_path=external / "model.pt",
            metrics_path=external / "metrics.json",
            report={
                "optimization": {
                    "effective_execution": {
                        "device": "0",
                        "batch": 8,
                        "workers": 4,
                    }
                }
            },
        )

    monkeypatch.setattr(optimization_cli, "train_candidate", train)
    assert optimization_cli.main(
        ["train", "--matrix", "matrix.yaml", "--candidate", EXPECTED_IDS[0]]
    ) == 0
    payload = _read_cli_stdout(capsys)
    assert payload["weight_path"] == "<external-path>/model.pt"
    assert payload["metrics_path"] == "<external-path>/metrics.json"
    assert str(tmp_path) not in json.dumps(payload)


def test_cli_parent_substitution_cannot_replace_external_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "nested/plan.json"
    output.parent.mkdir(parents=True)
    displaced = repository / REPORT_ROOT / "displaced"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / output.name
    sentinel.write_bytes(b"external-sentinel")
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    original_replace = optimization_cli._replace_entry
    raced = False

    def racing_replace(
        guard: object,
        source: str,
        target: str,
        source_handle: int | None,
        *,
        replace_existing: bool,
    ) -> None:
        nonlocal raced
        if not raced:
            raced = True
            output.parent.rename(displaced)
            output.parent.symlink_to(outside, target_is_directory=True)
        original_replace(
            guard,
            source,
            target,
            source_handle,
            replace_existing=replace_existing,
        )

    monkeypatch.setattr(optimization_cli, "_replace_entry", racing_replace)
    result = optimization_cli.main(
        [
            "plan",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(output),
        ]
    )

    assert result == 2
    assert raced is True
    assert sentinel.read_bytes() == b"external-sentinel"
    payload = _read_cli_stdout(capsys)
    assert payload["ok"] is False


def test_cli_post_promotion_failure_restores_existing_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "plan.json"
    output.parent.mkdir(parents=True)
    old_bytes = b'{"old":true}\n'
    output.write_bytes(old_bytes)
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )

    def fail_post_promotion_verification(*_args: object) -> None:
        raise OSError("forced post-promotion lstat failure")

    monkeypatch.setattr(
        optimization_cli,
        "_verify_promoted_report",
        fail_post_promotion_verification,
        raising=False,
    )
    result = optimization_cli.main(
        [
            "plan",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(output),
            "--overwrite-artifacts",
        ]
    )

    assert result == 2
    assert output.read_bytes() == old_bytes
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))
    assert not list(output.parent.glob(f".{output.name}.*.bak"))
    assert "forced post-promotion lstat failure" in str(
        _read_cli_stdout(capsys)["error"]
    )


@pytest.mark.parametrize(
    "leaking_message",
    [
        "cannot access C:/Users/alice/private",
        "cannot access /home/alice/private",
    ],
)
def test_cli_error_sanitizes_arbitrary_absolute_parent_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    leaking_message: str,
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)

    def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise OSError(leaking_message)

    monkeypatch.setattr(optimization_cli, "compare_candidates", fail)
    result = optimization_cli.main(
        [
            "compare",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(REPORT_ROOT / "report.json"),
        ]
    )

    assert result == 2
    error = str(_read_cli_stdout(capsys)["error"])
    assert error == "cannot access <external-path>"
    assert "alice" not in error
    assert "C:/" not in error
    assert "/home/" not in error


@pytest.mark.skipif(os.name != "nt", reason="Windows handle identity regression")
def test_cli_rejects_substituted_windows_parent_handle_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "nested/plan.json"
    output.parent.mkdir(parents=True)
    displaced = repository / REPORT_ROOT / "displaced"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / output.name
    sentinel.write_bytes(b"external-sentinel")
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    original_open = optimization_cli._open_windows_directory
    raced = False

    def open_with_substitution(path: Path) -> int:
        nonlocal raced
        if path == output.parent and not raced:
            raced = True
            output.parent.rename(displaced)
            outside.rename(output.parent)
            try:
                return original_open(path)
            finally:
                output.parent.rename(outside)
                displaced.rename(output.parent)
        return original_open(path)

    monkeypatch.setattr(
        optimization_cli,
        "_open_windows_directory",
        open_with_substitution,
    )

    assert optimization_cli.main(
        ["plan", "--matrix", "matrix.yaml", "--output", str(output)]
    ) == 2
    assert raced is True
    assert sentinel.read_bytes() == b"external-sentinel"
    assert "opened report parent identity does not match" in str(
        _read_cli_stdout(capsys)["error"]
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows pinned creation regression")
def test_cli_never_creates_temporary_report_through_substituted_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "nested/plan.json"
    output.parent.mkdir(parents=True)
    displaced = repository / REPORT_ROOT / "displaced"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel.bin"
    sentinel.write_bytes(b"external-sentinel")
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    original_open = optimization_cli.os.open

    def open_with_substitution(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        candidate = Path(path)
        if (
            dir_fd is None
            and candidate.parent == output.parent
            and candidate.name.endswith(".tmp")
        ):
            output.parent.rename(displaced)
            output.parent.symlink_to(outside, target_is_directory=True)
            try:
                return original_open(path, flags, mode)
            finally:
                output.parent.unlink()
                displaced.rename(output.parent)
        if dir_fd is None:
            return original_open(path, flags, mode)
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(optimization_cli.os, "open", open_with_substitution)

    assert optimization_cli.main(
        ["plan", "--matrix", "matrix.yaml", "--output", str(output)]
    ) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "selection_split": "val"
    }
    assert list(outside.iterdir()) == [sentinel]
    assert _read_cli_stdout(capsys)["ok"] is True


def test_cli_overwrite_restores_old_report_when_replace_completes_then_throws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "plan.json"
    output.parent.mkdir(parents=True)
    old_bytes = b'{"old":true}\n'
    output.write_bytes(old_bytes)
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    original_replace = optimization_cli._replace_entry
    completed = False

    def replace_then_throw(*args: object, **kwargs: object) -> None:
        nonlocal completed
        original_replace(*args, **kwargs)
        if not completed:
            completed = True
            raise OSError("replace completed before failure surfaced")

    monkeypatch.setattr(optimization_cli, "_replace_entry", replace_then_throw)

    assert optimization_cli.main(
        [
            "plan",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(output),
            "--overwrite-artifacts",
        ]
    ) == 2
    assert completed is True
    assert output.read_bytes() == old_bytes
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))
    assert not list(output.parent.glob(f".{output.name}.*.bak"))
    assert "replace completed before failure surfaced" in str(
        _read_cli_stdout(capsys)["error"]
    )


def test_cli_no_overwrite_atomically_rejects_concurrent_target_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "plan.json"
    concurrent_bytes = b'{"concurrent":true}\n'
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    original_replace = optimization_cli._replace_entry
    raced = False

    def create_target_then_replace(*args: object, **kwargs: object) -> None:
        nonlocal raced
        if not raced:
            raced = True
            output.write_bytes(concurrent_bytes)
        original_replace(*args, **kwargs)

    monkeypatch.setattr(
        optimization_cli,
        "_replace_entry",
        create_target_then_replace,
    )

    assert optimization_cli.main(
        ["plan", "--matrix", "matrix.yaml", "--output", str(output)]
    ) == 2
    assert raced is True
    assert output.read_bytes() == concurrent_bytes
    assert "appeared" in str(_read_cli_stdout(capsys)["error"])


@pytest.mark.parametrize(
    "leaking_message",
    [
        "cannot access C:/Users/Alice Smith/private",
        "cannot access /home/Alice Smith/private",
    ],
)
def test_cli_error_redacts_complete_absolute_path_containing_spaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    leaking_message: str,
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)

    def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise OSError(leaking_message)

    monkeypatch.setattr(optimization_cli, "compare_candidates", fail)
    assert optimization_cli.main(
        [
            "compare",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(REPORT_ROOT / "report.json"),
        ]
    ) == 2
    assert _read_cli_stdout(capsys)["error"] == "cannot access <external-path>"


def test_cli_keyboard_interrupt_propagates_when_rollback_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "plan.json"
    output.parent.mkdir(parents=True)
    output.write_text('{"old":true}\n', encoding="utf-8")
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    original_replace = optimization_cli._replace_entry

    def fail_rollback(*args: object, **kwargs: object) -> None:
        source = str(args[1])
        if source.endswith(".bak"):
            raise OSError("rollback failed")
        original_replace(*args, **kwargs)

    def interrupt_verification(*_args: object) -> None:
        raise KeyboardInterrupt("stop")

    monkeypatch.setattr(optimization_cli, "_replace_entry", fail_rollback)
    monkeypatch.setattr(
        optimization_cli,
        "_verify_promoted_report",
        interrupt_verification,
    )

    with pytest.raises(KeyboardInterrupt, match="stop"):
        optimization_cli.main(
            [
                "plan",
                "--matrix",
                "matrix.yaml",
                "--output",
                str(output),
                "--overwrite-artifacts",
            ]
        )
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(os.name != "nt", reason="Windows pinned creation regression")
@pytest.mark.parametrize("failure_call", [1, 2])
def test_cli_partial_windows_transaction_write_cleans_created_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure_call: int,
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "plan.json"
    output.parent.mkdir(parents=True)
    old_bytes = b'{"old":true}\n'
    if failure_call == 2:
        output.write_bytes(old_bytes)
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )
    original_write = optimization_cli._write_windows_entry
    calls = 0

    def write_then_fail(handle: int, payload: bytes) -> None:
        nonlocal calls
        calls += 1
        original_write(handle, payload)
        if calls == failure_call:
            raise OSError("forced transaction fsync failure")

    monkeypatch.setattr(
        optimization_cli,
        "_write_windows_entry",
        write_then_fail,
    )

    assert optimization_cli.main(
        [
            "plan",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(output),
            *(("--overwrite-artifacts",) if failure_call == 2 else ()),
        ]
    ) == 2
    if failure_call == 2:
        assert output.read_bytes() == old_bytes
    else:
        assert not output.exists()
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))
    assert not list(output.parent.glob(f".{output.name}.*.bak"))
    assert "forced transaction fsync failure" in str(
        _read_cli_stdout(capsys)["error"]
    )


def test_posix_partial_transaction_write_unlinks_through_parent_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = Path("/repository") / REPORT_ROOT / "plan.json"
    guard = optimization_cli._ParentGuard(output, output.parent)
    guard.descriptors.append(101)
    calls: list[tuple[object, ...]] = []

    monkeypatch.setattr(optimization_cli.os, "open", lambda *_args, **_kwargs: 202)
    monkeypatch.setattr(
        optimization_cli.os,
        "write",
        lambda descriptor, payload: len(payload),
    )
    monkeypatch.setattr(
        optimization_cli.os,
        "fsync",
        lambda descriptor: (_ for _ in ()).throw(OSError("forced fsync failure")),
    )
    monkeypatch.setattr(
        optimization_cli.os,
        "close",
        lambda descriptor: calls.append(("close", descriptor)),
    )
    monkeypatch.setattr(
        optimization_cli.os,
        "unlink",
        lambda name, *, dir_fd: calls.append(("unlink", name, dir_fd)),
    )

    with pytest.raises(OSError, match="forced fsync failure"):
        guard.create(".plan.json.test.tmp", b"complete-payload")

    assert calls == [
        ("close", 202),
        ("unlink", ".plan.json.test.tmp", 101),
    ]


@pytest.mark.skipif(os.name != "nt", reason="Windows close failure regression")
@pytest.mark.parametrize(
    "active_error",
    [KeyboardInterrupt("stop"), RuntimeError("bug")],
)
def test_cli_preserves_active_base_exception_when_handle_close_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    active_error: BaseException,
) -> None:
    repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    output = repository / REPORT_ROOT / "plan.json"
    monkeypatch.setattr(
        optimization_cli,
        "build_execution_plan",
        lambda *_args, **_kwargs: {"selection_split": "val"},
    )

    def fail_verification(*_args: object) -> None:
        raise active_error

    original_close = optimization_cli._close_windows_handle

    def close_then_fail(handle: int) -> None:
        original_close(handle)
        raise OSError("forced handle close failure")

    monkeypatch.setattr(
        optimization_cli,
        "_verify_promoted_report",
        fail_verification,
    )
    monkeypatch.setattr(
        optimization_cli,
        "_close_windows_handle",
        close_then_fail,
    )

    with pytest.raises(type(active_error)) as caught:
        optimization_cli.main(
            ["plan", "--matrix", "matrix.yaml", "--output", str(output)]
        )
    assert caught.value is active_error
    assert capsys.readouterr().out == ""


_PUNCTUATED_ABSOLUTE_PATH_CASES = [
    (f"C:/Users/Alice{punctuation}Smith/private", punctuation)
    for punctuation in ",()[]{};"
] + [
    (f"/home/Alice{punctuation}Smith/private", punctuation)
    for punctuation in ",()[]{};"
]


@pytest.mark.parametrize(
    ("private_path", "punctuation"),
    _PUNCTUATED_ABSOLUTE_PATH_CASES,
)
@pytest.mark.parametrize("quoted", [False, True])
def test_cli_error_redacts_complete_punctuated_absolute_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    private_path: str,
    punctuation: str,
    quoted: bool,
) -> None:
    _repository, _matrix, _loaded = _configure_cli_repository(tmp_path, monkeypatch)
    shown = f"'{private_path}'" if quoted else private_path

    def fail(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise OSError(f"candidate metrics_path invalid at {shown}: access denied")

    monkeypatch.setattr(optimization_cli, "compare_candidates", fail)
    assert optimization_cli.main(
        [
            "compare",
            "--matrix",
            "matrix.yaml",
            "--output",
            str(REPORT_ROOT / "report.json"),
        ]
    ) == 2

    error = str(_read_cli_stdout(capsys)["error"])
    expected_path = "'<external-path>'" if quoted else "<external-path>"
    assert error == f"candidate metrics_path invalid at {expected_path}: access denied"
    assert punctuation not in error
    assert "Alice" not in error
