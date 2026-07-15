import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from common.errors import InputError
from data_pipeline.dataset import MultiModalManifestDataset, pil_to_chw_float32
from tools.build_incremental_manifest import build_incremental_manifest
from tools.build_scene_manifest import build_scene_manifest
from tools.make_processed_yolo_dataset import make_processed_dataset, process_image
from tools.prepare_yolo_dataset import DatasetRecord, materialize_dataset, split_records


ROOT = Path(__file__).resolve().parents[1]


def make_yolo_dataset(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    records = []
    for sensor, scene in (("ir", "air"), ("sar", "sea")):
        for index in range(20):
            stem = f"{sensor}_r1_base_{scene}_{index:06d}"
            image = source / f"{stem}.png"
            label = source / f"{stem}.txt"
            Image.fromarray(np.full((16, 16), 64 + index, dtype=np.uint8)).save(image)
            label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            records.append(DatasetRecord(stem, image, label, sensor, scene, index))

    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "yolo"
    materialize_dataset(split, ["vehicle"], output, seed=7, group_span=5)
    return output


def test_processed_dataset_preserves_metadata_and_labels(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "processed"

    summary = make_processed_dataset(dataset, output, mode="sharpen")

    assert summary["mode"] == "sharpen"
    assert (output / "dataset.yaml").is_file()
    assert (output / "split_manifest.json").is_file()
    assert (output / "split_manifest.csv").is_file()
    assert (output / "augmentation_report.md").is_file()
    assert yaml.safe_load((output / "dataset.yaml").read_text(encoding="utf-8"))["names"] == {0: "vehicle"}
    assert sorted(path.name for path in (dataset / "labels" / "train").glob("*.txt")) == sorted(
        path.name for path in (output / "labels" / "train").glob("*.txt")
    )


def test_denoise_strength_modes_are_supported_and_recorded(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "denoise_light"

    summary = make_processed_dataset(dataset, output, mode="denoise_light")

    report = (output / "augmentation_report.md").read_text(encoding="utf-8")
    assert summary["mode"] == "denoise_light"
    assert "denoise_light" in report
    assert "median_filter_size: 3" in report


def test_modality_specific_processing_keeps_ir_raw_and_processes_sar(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    sar_image_path = next((dataset / "images" / "train").glob("sar_*.png"))
    ir_image_path = next((dataset / "images" / "train").glob("ir_*.png"))
    sar_array = np.zeros((16, 16), dtype=np.uint8)
    sar_array[8, 8] = 255
    Image.fromarray(sar_array).save(sar_image_path)

    output = tmp_path / "sar_denoise"
    summary = make_processed_dataset(dataset, output, mode="raw", ir_mode="raw", sar_mode="denoise")

    out_sar = np.asarray(Image.open(output / "images" / "train" / sar_image_path.name))
    out_ir = np.asarray(Image.open(output / "images" / "train" / ir_image_path.name))
    src_sar = np.asarray(Image.open(sar_image_path))
    src_ir = np.asarray(Image.open(ir_image_path))
    assert summary["effective_modes"] == {"IR": "raw", "SAR": "denoise"}
    assert np.array_equal(out_ir, src_ir)
    assert not np.array_equal(out_sar, src_sar)


def test_process_image_denoise_strengths_use_different_parameters():
    image = Image.fromarray(np.eye(9, dtype=np.uint8) * 255)

    light = np.asarray(process_image(image, "denoise_light"))
    strong = np.asarray(process_image(image, "denoise_strong"))

    assert not np.array_equal(light, strong)


def test_scene_manifest_has_expected_fields(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "scene_manifest.csv"

    rows = build_scene_manifest(dataset, output, process_version="raw")

    with output.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header == ["image_path", "split", "scene_label", "sensor_type", "process_version"]
    assert rows
    assert {row["process_version"] for row in rows} == {"raw"}


def test_incremental_manifest_uses_existing_splits_and_class_ids(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    output = tmp_path / "incremental_split_manifest.csv"

    rows = build_incremental_manifest(dataset, output)

    assert rows
    assert {row["stage"] for row in rows} <= {"base_train", "base_val", "base_test"}
    assert all(row["class_ids"] == "0" for row in rows)


def test_incremental_manifest_rejects_missing_label(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    label = next((dataset / "labels").rglob("*.txt"))
    label.unlink()

    with pytest.raises(InputError, match=label.name):
        build_incremental_manifest(dataset, tmp_path / "incremental.csv")


def test_split_manifest_csv_matches_json_counts(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    manifest = json.loads((dataset / "split_manifest.json").read_text(encoding="utf-8"))
    with (dataset / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == sum(manifest["counts"].values())
    assert {"image_path", "label_path", "split", "sensor_type", "scene_label"}.issubset(rows[0])


def test_dataset_optional_transform_can_return_normalized_chw_array(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)

    default_sample = MultiModalManifestDataset(dataset / "split_manifest.csv")[0]
    transformed_sample = MultiModalManifestDataset(
        dataset / "split_manifest.csv",
        transform=pil_to_chw_float32,
    )[0]

    assert isinstance(default_sample["image"], Image.Image)
    image = transformed_sample["image"]
    assert isinstance(image, np.ndarray)
    assert image.dtype == np.float32
    assert image.shape == (3, 16, 16)
    assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0


def test_dataset_accepts_present_empty_label_file(tmp_path: Path):
    label = tmp_path / "empty.txt"
    label.write_text("", encoding="utf-8")
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    labels = dataset._read_detection_labels({"label_path": label.name})

    assert labels.shape == (0, 5)
    assert labels.dtype == np.float32


@pytest.mark.parametrize(
    "content, message",
    [
        ("0 0.5 0.5 0.2\n", "expected 5 columns"),
        ("x 0.5 0.5 0.2 0.2\n", "class id"),
        ("0 nan 0.5 0.2 0.2\n", "finite"),
        ("0 1.2 0.5 0.2 0.2\n", "outside image bounds"),
    ],
)
def test_dataset_rejects_malformed_labels(tmp_path: Path, content: str, message: str):
    label = tmp_path / "bad.txt"
    label.write_text(content, encoding="utf-8")
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    with pytest.raises(InputError, match=message):
        dataset._read_detection_labels({"label_path": label.name})


def test_dataset_rejects_missing_label(tmp_path: Path):
    dataset = object.__new__(MultiModalManifestDataset)
    dataset.manifest_path = tmp_path / "manifest.csv"

    with pytest.raises(InputError, match="missing.txt"):
        dataset._read_detection_labels({"label_path": "missing.txt"})


def test_classification_dataset_rejects_unknown_scene(tmp_path: Path):
    image = tmp_path / "ir_r1_base_unknown_000001.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(image)
    manifest = tmp_path / "scene.csv"
    manifest.write_text(
        "image_path,scene_label,sensor_type,split\n"
        f"{image.name},unknown,IR,test\n",
        encoding="utf-8",
    )

    dataset = MultiModalManifestDataset(manifest, mode="classification")

    with pytest.raises(InputError, match=rf"unknown scene_label .*{manifest.name}"):
        dataset[0]


def test_canonical_base_split_is_path_free_and_frozen():
    config = yaml.safe_load((ROOT / "configs/data_split_v1.yaml").read_text(encoding="utf-8"))
    with (ROOT / config["canonical_manifest"]).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 750
    assert Counter(row["split"] for row in rows) == Counter({"train": 540, "val": 104, "test": 106})
    assert len({row["filename"] for row in rows}) == 750
    assert all(Path(row["filename"]).name == row["filename"] for row in rows)
    assert all(len(row["image_sha256"]) == 64 and len(row["label_sha256"]) == 64 for row in rows)


def test_split_and_downstream_manifests_use_relative_paths(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    scene = tmp_path / "docs" / "scene.csv"
    incremental = tmp_path / "docs" / "incremental.csv"

    build_scene_manifest(dataset, scene, process_version="raw")
    build_incremental_manifest(dataset, incremental)

    with (dataset / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        split_row = next(csv.DictReader(handle))
    with scene.open(newline="", encoding="utf-8") as handle:
        scene_row = next(csv.DictReader(handle))
    with incremental.open(newline="", encoding="utf-8") as handle:
        incremental_row = next(csv.DictReader(handle))

    assert not Path(split_row["image_path"]).is_absolute()
    assert not Path(split_row["label_path"]).is_absolute()
    assert not Path(scene_row["image_path"]).is_absolute()
    assert not Path(incremental_row["image_path"]).is_absolute()
    assert not Path(incremental_row["label_path"]).is_absolute()
    assert MultiModalManifestDataset(scene, mode="classification")[0]["image"].size == (16, 16)
    assert MultiModalManifestDataset(incremental, mode="detection")[0]["labels"].shape[1] == 5


def test_dataset_keeps_absolute_manifest_path_compatibility(tmp_path: Path):
    image = tmp_path / "ir_r1_base_air_000001.png"
    label = tmp_path / "ir_r1_base_air_000001.txt"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(image)
    label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    manifest = tmp_path / "absolute.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label_path", "split"])
        writer.writeheader()
        writer.writerow({"image_path": str(image.resolve()), "label_path": str(label.resolve()), "split": "train"})

    sample = MultiModalManifestDataset(manifest, mode="detection")[0]

    assert sample["image"].size == (8, 8)
    assert sample["labels"].shape == (1, 5)
