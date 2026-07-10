from pathlib import Path

import numpy as np
from PIL import Image

from tools.prepare_yolo_dataset import (
    DatasetRecord,
    materialize_dataset,
    split_records,
)


def make_records(tmp_path: Path) -> list[DatasetRecord]:
    records = []
    for sensor, scene in (("ir", "air"), ("sar", "sea")):
        for index in range(20):
            stem = f"{sensor}_r1_base_{scene}_{index:06d}"
            image = tmp_path / f"{stem}.png"
            label = tmp_path / f"{stem}.txt"
            Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(image)
            label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            records.append(DatasetRecord(stem, image, label, sensor, scene, index))
    return records


def test_grouped_split_is_deterministic_and_disjoint(tmp_path: Path):
    records = make_records(tmp_path)

    first = split_records(records, seed=20260705, group_span=5)
    second = split_records(records, seed=20260705, group_span=5)

    assert first == second
    split_stems = [{record.stem for record in values} for values in (first.train, first.val, first.test)]
    assert split_stems[0].isdisjoint(split_stems[1])
    assert split_stems[0].isdisjoint(split_stems[2])
    assert split_stems[1].isdisjoint(split_stems[2])
    group_sets = [
        {(record.sensor, record.scene, record.numeric_id // 5) for record in values}
        for values in (first.train, first.val, first.test)
    ]
    assert group_sets[0].isdisjoint(group_sets[1])
    assert group_sets[0].isdisjoint(group_sets[2])
    assert group_sets[1].isdisjoint(group_sets[2])


def test_materialize_writes_yolo_tree_and_manifest(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "classes.txt").write_text("soldier\n", encoding="utf-8")
    records = make_records(source)
    split = split_records(records, seed=7, group_span=5)
    output = tmp_path / "output"

    manifest = materialize_dataset(split, ["soldier"], output, seed=7, group_span=5)

    assert (output / "dataset.yaml").is_file()
    assert (output / "split_manifest.json").is_file()
    assert manifest["counts"]["train"] == len(split.train)
    for name, values in (("train", split.train), ("val", split.val), ("test", split.test)):
        assert len(list((output / "images" / name).glob("*.png"))) == len(values)
        assert len(list((output / "labels" / name).glob("*.txt"))) == len(values)
