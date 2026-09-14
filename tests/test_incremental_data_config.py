"""Dependency-light safety tests for incremental YOLO data views."""

from __future__ import annotations

from pathlib import Path
import csv

import numpy as np
import pytest
import yaml
from PIL import Image

from incremental.data_config import build_proxy_data_yaml


def _write_manifest(
    path: Path,
    *,
    image_path: Path,
    label_path: Path,
    stage: str,
    class_ids: str = "3",
) -> None:
    path.write_text(
        "image_path,label_path,split,stage,class_ids,sensor_type,scene_label\n"
        f"{image_path},{label_path},incremental,{stage},{class_ids},IR,air\n",
        encoding="utf-8",
    )


def _write_sample(tmp_path: Path, label_text: str) -> tuple[Path, Path]:
    image_dir = tmp_path / "source" / "images" / "incremental"
    label_dir = tmp_path / "source" / "labels" / "incremental"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    image_path = image_dir / "sample.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    label_path = label_dir / "sample.txt"
    label_path.write_text(label_text, encoding="utf-8")
    return image_path, label_path


def _write_stratified_manifest(tmp_path: Path, *, counts: tuple[int, ...] = (5, 5)) -> Path:
    source = tmp_path / "source"
    image_dir = source / "images" / "incremental"
    label_dir = source / "labels" / "incremental"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    manifest = tmp_path / "manifest.csv"
    fields = (
        "image_path", "label_path", "split", "stage", "class_ids",
        "sensor_type", "scene_label",
    )
    strata = (("sea", "2|4"), ("forest", "3|5"))
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (scene, class_ids), count in zip(strata, counts):
            for index in range(1, count + 1):
                stem = f"ir_r2_inc_{scene}_{index:06d}"
                image = image_dir / f"{stem}.png"
                label = label_dir / f"{stem}.txt"
                image.write_bytes(b"png:" + stem.encode("ascii"))
                label.write_text(
                    "".join(
                        f"{class_id} 0.5 0.5 0.1 0.1\n"
                        for class_id in class_ids.split("|")
                    ),
                    encoding="utf-8",
                )
                writer.writerow(
                    {
                        "image_path": image,
                        "label_path": label,
                        "split": "incremental",
                        "stage": "incremental_round_1",
                        "class_ids": class_ids,
                        "sensor_type": "IR",
                        "scene_label": scene,
                    }
                )
    return manifest


def _list_stems(path: str | Path) -> set[str]:
    return {Path(line).stem for line in Path(path).read_text(encoding="utf-8").splitlines()}


@pytest.mark.parametrize("class_ids", ["0|3", "0"])
def test_preserve_old_labels_keeps_all_r2_supervision(tmp_path: Path, class_ids: str) -> None:
    label_text = "".join(f"{cls} 0.5 0.5 0.1 0.1\n" for cls in class_ids.split("|"))
    image, label = _write_sample(tmp_path, label_text)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, image_path=image, label_path=label,
                    stage="incremental_round_1", class_ids=class_ids)
    result = build_proxy_data_yaml(
        manifest, tmp_path / "out/data.yaml", old_class_ids={0, 1, 2},
        new_class_ids={3}, stage_filter={"incremental_round_1"}, preserve_old_labels=True,
    )
    assert result["train_images"] == 1
    assert result["filtered_old_labels"] == 0
    assert (Path(result["proxy_labels_dir"]) / "sample.txt").read_text() == label_text
    assert label.read_text() == label_text


@pytest.mark.parametrize("preserve_old_labels", [False, True])
def test_base_train_is_rejected_even_when_proxy_opt_in_is_requested(
    tmp_path: Path, preserve_old_labels: bool,
) -> None:
    image_path, label_path = _write_sample(tmp_path, "3 0.5 0.5 0.1 0.1\n")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, image_path=image_path, label_path=label_path, stage="base_train")

    with pytest.raises(SystemExit, match="base_train"):
        build_proxy_data_yaml(
            manifest,
            tmp_path / "data.yaml",
            old_class_ids={0, 1, 2},
            new_class_ids={3},
            stage_filter={"base_train"},
            allow_base_train=True,
            preserve_old_labels=preserve_old_labels,
        )


@pytest.mark.parametrize("existing", ["data.yaml", "proxy_dataset/labels/train/sample.txt"])
def test_preservation_refuses_to_overwrite_existing_artifacts(tmp_path: Path, existing: str) -> None:
    image, label = _write_sample(tmp_path, "3 0.5 0.5 0.1 0.1\n")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, image_path=image, label_path=label, stage="incremental_round_1")
    old_artifact = tmp_path / "out" / existing
    old_artifact.parent.mkdir(parents=True)
    old_artifact.write_bytes(b"previous-run")
    with pytest.raises(ValueError, match="already exists.*new output"):
        build_proxy_data_yaml(
            manifest, tmp_path / "out/data.yaml", old_class_ids={0, 1, 2},
            new_class_ids={3}, stage_filter={"incremental_round_1"}, preserve_old_labels=True,
        )
    assert old_artifact.read_bytes() == b"previous-run"


def test_sar_denoise_light_materializes_processed_images_without_mutating_source(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    image_dir.mkdir()
    label_dir.mkdir()
    image_path = image_dir / "sample.png"
    Image.fromarray(np.array([[0, 255, 0], [255, 0, 255], [0, 255, 0]], dtype="uint8")).save(image_path)
    source_bytes = image_path.read_bytes()
    label_path = label_dir / "sample.txt"
    label_path.write_text("4 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        image_path=image_path,
        label_path=label_path,
        stage="incremental_round_1",
        class_ids="4",
    )

    output = tmp_path / "artifact" / "data.yaml"
    build_proxy_data_yaml(
        manifest,
        output,
        old_class_ids={0, 1, 2, 3},
        new_class_ids={4, 5},
        stage_filter={"incremental_round_1"},
        image_process_mode="denoise_light",
        sensor_type="SAR",
        class_names={4: "new_four", 5: "new_five"},
    )

    processed = output.parent / "proxy_dataset" / "images" / "train" / "sample.png"
    assert image_path.read_bytes() == source_bytes
    assert processed.is_file()
    assert processed.read_bytes() != source_bytes
    assert yaml.safe_load(output.read_text(encoding="utf-8"))["image_process_mode"] == "denoise_light"


def test_incremental_round_uses_an_isolated_image_label_pair(tmp_path: Path) -> None:
    image_path, label_path = _write_sample(
        tmp_path,
        "0 0.5 0.5 0.1 0.1\n3 0.25 0.25 0.2 0.2\n",
    )
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        image_path=image_path,
        label_path=label_path,
        stage="incremental_round_1",
    )
    output = tmp_path / "artifacts" / "round_1" / "data.yaml"

    result = build_proxy_data_yaml(
        manifest,
        output,
        old_class_ids={0, 1, 2},
        new_class_ids={3},
        stage_filter={"incremental_round_1"},
    )

    isolated_root = output.parent / "proxy_dataset"
    isolated_image = isolated_root / "images" / "train" / "sample.png"
    isolated_label = isolated_root / "labels" / "train" / "sample.txt"
    assert result["train_images"] == 1
    assert isolated_image.is_file()
    assert isolated_label.read_text(encoding="utf-8") == "3 0.25 0.25 0.2 0.2\n"
    assert isolated_image.as_posix() in (isolated_root / "train_list.txt").read_text(encoding="utf-8")


def test_incremental_round_rejects_undeclared_label_class(tmp_path: Path) -> None:
    image_path, label_path = _write_sample(tmp_path, "9 0.5 0.5 0.1 0.1\n")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        image_path=image_path,
        label_path=label_path,
        stage="incremental_round_1",
    )

    with pytest.raises(ValueError, match="not declared"):
        build_proxy_data_yaml(
            manifest,
            tmp_path / "data.yaml",
            old_class_ids={0, 1, 2},
            new_class_ids={3},
            stage_filter={"incremental_round_1"},
        )


def test_incremental_data_uses_the_canonical_class_config_not_hard_coded_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import incremental.data_config as data_config

    image_path, label_path = _write_sample(tmp_path, "3 0.5 0.5 0.1 0.1\n")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        image_path=image_path,
        label_path=label_path,
        stage="incremental_round_1",
    )
    canonical_config = tmp_path / "data_split.yaml"
    canonical_config.write_text(
        "classes:\n  - class_zero\n  - class_one\n  - class_two\n  - class_three\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(data_config, "_CANONICAL_CLASS_CONFIG", canonical_config)

    data_config.build_proxy_data_yaml(
        manifest,
        tmp_path / "incremental_data.yaml",
        old_class_ids={0, 1, 2},
        new_class_ids={3},
        stage_filter={"incremental_round_1"},
    )

    assert yaml.safe_load((tmp_path / "incremental_data.yaml").read_text(encoding="utf-8"))["names"] == {
        0: "class_zero",
        1: "class_one",
        2: "class_two",
        3: "class_three",
    }


def test_incremental_data_can_load_future_class_names_from_an_official_classes_file(
    tmp_path: Path,
) -> None:
    from incremental.data_config import load_class_names_file

    classes = tmp_path / "classes.txt"
    classes.write_text("old_a\nold_b\nnew_c\n", encoding="utf-8")

    assert load_class_names_file(classes) == {0: "old_a", 1: "old_b", 2: "new_c"}


def test_validation_holdout_is_deterministic_disjoint_and_stratified(tmp_path: Path) -> None:
    manifest = _write_stratified_manifest(tmp_path)
    summaries = []
    configs = []
    for name in ("first", "second"):
        output = tmp_path / name / "incremental_data.yaml"
        summaries.append(
            build_proxy_data_yaml(
                manifest,
                output,
                old_class_ids={0, 1, 2, 3},
                new_class_ids={4, 5},
                class_names={4: "patrol_boat", 5: "armored_vehicle"},
                stage_filter={"incremental_round_1"},
                preserve_old_labels=True,
                validation_fraction=0.2,
                validation_seed=20260705,
            )
        )
        configs.append(yaml.safe_load(output.read_text(encoding="utf-8")))

    first_train = _list_stems(configs[0]["train"])
    first_val = _list_stems(configs[0]["val"])
    assert first_train.isdisjoint(first_val)
    assert first_train == _list_stems(configs[1]["train"])
    assert first_val == _list_stems(configs[1]["val"])
    assert len(first_train) == 8
    assert len(first_val) == 2
    assert configs[0]["train"] != configs[0]["val"]
    assert configs[0]["test"] == configs[0]["val"]
    assert summaries[0]["train_images"] == 8
    assert summaries[0]["val_images"] == 2
    assert summaries[0]["validation_split"]["train_class_ids"] == [2, 3, 4, 5]
    assert summaries[0]["validation_split"]["val_class_ids"] == [2, 3, 4, 5]
    assert len(summaries[0]["validation_split"]["train_list_sha256"]) == 64
    assert len(summaries[0]["validation_split"]["val_list_sha256"]) == 64
    assert configs[0]["validation_split"] == summaries[0]["validation_split"]
    for split in ("train", "val"):
        assert len(list((tmp_path / "first/proxy_dataset/images" / split).glob("*.png")))
        assert len(list((tmp_path / "first/proxy_dataset/labels" / split).glob("*.txt")))


def test_validation_holdout_rejects_a_stratum_that_cannot_be_split(tmp_path: Path) -> None:
    manifest = _write_stratified_manifest(tmp_path, counts=(1, 5))

    with pytest.raises(ValueError, match="stratum.*at least two"):
        build_proxy_data_yaml(
            manifest,
            tmp_path / "out/incremental_data.yaml",
            old_class_ids={0, 1, 2, 3},
            new_class_ids={4, 5},
            class_names={4: "patrol_boat", 5: "armored_vehicle"},
            stage_filter={"incremental_round_1"},
            preserve_old_labels=True,
            validation_fraction=0.2,
            validation_seed=20260705,
        )
