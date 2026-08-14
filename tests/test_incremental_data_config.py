"""Dependency-light safety tests for incremental YOLO data views."""

from __future__ import annotations

from pathlib import Path

import pytest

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


def test_base_train_is_rejected_even_when_proxy_opt_in_is_requested(tmp_path: Path) -> None:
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
        )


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
