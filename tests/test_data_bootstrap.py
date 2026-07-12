import csv
import hashlib
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from tools.bootstrap_local_data import bootstrap_local_data, build_parser
from tools.prepare_yolo_dataset import DatasetRecord, split_records


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_source_and_config(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "source"
    source.mkdir()
    (source / "classes.txt").write_text("vehicle\n", encoding="utf-8")
    records = []
    for sensor, scene in (("ir", "air"), ("sar", "sea")):
        for index in range(12):
            stem = f"{sensor}_r1_base_{scene}_{index:06d}"
            image = source / f"{stem}.png"
            label = source / f"{stem}.txt"
            Image.fromarray(np.full((8, 8), index, dtype=np.uint8)).save(image)
            label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
            records.append(DatasetRecord(stem, image, label, sensor, scene, index))

    split = split_records(records, seed=13, group_span=2)
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "docs").mkdir()
    canonical = repo / "docs" / "base_split_manifest.csv"
    with canonical.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "split", "group", "sensor_type", "scene_label", "image_sha256", "label_sha256"
        ])
        writer.writeheader()
        for split_name, values in (("train", split.train), ("val", split.val), ("test", split.test)):
            for record in values:
                writer.writerow({
                    "filename": record.image.name,
                    "split": split_name,
                    "group": record.numeric_id // 2,
                    "sensor_type": record.sensor.upper(),
                    "scene_label": record.scene,
                    "image_sha256": sha256(record.image),
                    "label_sha256": sha256(record.label),
                })

    config = repo / "configs" / "data_split_v1.yaml"
    config.write_text(yaml.safe_dump({
        "version": "test_split_v1",
        "canonical_manifest": "docs/base_split_manifest.csv",
        "seed": 13,
        "group_span": 2,
        "expected_counts": {
            "train": len(split.train), "val": len(split.val), "test": len(split.test)
        },
        "classes": ["vehicle"],
    }, sort_keys=False), encoding="utf-8")
    return source, config, records[0].label


def test_bootstrap_materializes_canonical_split_and_portable_manifests(tmp_path: Path):
    source, config, _ = make_source_and_config(tmp_path)
    output = tmp_path / "local" / "artifacts" / "yolo_dataset"
    scene = tmp_path / "local" / "docs" / "scene.csv"
    incremental = tmp_path / "local" / "docs" / "incremental.csv"

    result = bootstrap_local_data(source, config, output, scene, incremental)

    assert result["ok"] is True
    assert result["split_version"] == "test_split_v1"
    assert sum(result["counts"].values()) == 24
    assert result["hashes_verified"] == 24
    assert (output / "dataset.yaml").is_file()
    assert scene.is_file()
    assert incremental.is_file()
    assert not Path(next(csv.DictReader(scene.open(newline="", encoding="utf-8")))["image_path"]).is_absolute()


def test_bootstrap_rejects_changed_source_label(tmp_path: Path):
    source, config, changed_label = make_source_and_config(tmp_path)
    changed_label.write_text("0 0.4 0.4 0.25 0.25\n", encoding="utf-8")

    try:
        bootstrap_local_data(
            source,
            config,
            tmp_path / "artifacts" / "yolo_dataset",
            tmp_path / "docs" / "scene.csv",
            tmp_path / "docs" / "incremental.csv",
        )
    except ValueError as exc:
        assert changed_label.with_suffix(".png").name in str(exc)
        assert "label_sha256 mismatch" in str(exc)
    else:
        raise AssertionError("bootstrap accepted a changed source label")


def test_bootstrap_cli_does_not_expose_random_split_parameters():
    destinations = {action.dest for action in build_parser()._actions}

    assert "seed" not in destinations
    assert "group_span" not in destinations


def test_bootstrap_rejects_stale_materialized_file_with_same_name(tmp_path: Path):
    source, config, _ = make_source_and_config(tmp_path)
    repository_root = config.parent.parent
    with (repository_root / "docs" / "base_split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    output = tmp_path / "artifacts" / "yolo_dataset"
    stale = output / "images" / row["split"] / row["filename"]
    stale.parent.mkdir(parents=True)
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(stale)

    try:
        bootstrap_local_data(
            source,
            config,
            output,
            tmp_path / "docs" / "scene.csv",
            tmp_path / "docs" / "incremental.csv",
        )
    except ValueError as exc:
        assert row["filename"] in str(exc)
        assert "materialized image hash mismatch" in str(exc)
    else:
        raise AssertionError("stale materialized image was accepted")
