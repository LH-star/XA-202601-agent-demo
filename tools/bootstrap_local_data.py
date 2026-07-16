"""Materialize the frozen team split from a member's verified source data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from common.errors import AgentError, ConfigError
from data_pipeline.dataset import MultiModalManifestDataset
from tools.audit_dataset import audit_dataset, write_audit_outputs
from tools.build_incremental_manifest import build_incremental_manifest
from tools.build_scene_manifest import build_scene_manifest
from tools.prepare_yolo_dataset import (
    SUCCESS_METADATA_NAMES,
    DatasetSplit,
    invalidate_success_metadata,
    load_records,
    materialize_dataset,
    path_aliases_tree_member,
    paths_overlap,
    split_records_from_manifest,
)


def _load_config(config_path: str | Path) -> tuple[dict[str, object], Path]:
    path = Path(config_path).resolve()
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"unable to parse data split config: {path}") from exc
    if not isinstance(config, dict):
        raise ValueError("data split config must be a mapping")
    required = {"version", "canonical_manifest", "seed", "group_span", "expected_counts", "classes"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"data split config missing keys: {sorted(missing)}")
    if not isinstance(config["version"], str) or not config["version"]:
        raise ValueError("data split version must be a non-empty string")
    if (
        isinstance(config["group_span"], bool)
        or not isinstance(config["group_span"], int)
        or config["group_span"] <= 0
    ):
        raise ValueError("group_span must be a positive integer")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")
    if not isinstance(config["classes"], list) or not all(isinstance(item, str) and item for item in config["classes"]):
        raise ValueError("classes must be a non-empty string list")
    counts = config["expected_counts"]
    if not isinstance(counts, dict) or set(counts) != {"train", "val", "test"}:
        raise ValueError("expected_counts must define train, val and test")
    if not all(
        not isinstance(value, bool) and isinstance(value, int) and value >= 0
        for value in counts.values()
    ):
        raise ValueError("expected_counts values must be non-negative integers")
    repository_root = path.parent.parent
    canonical = (repository_root / str(config["canonical_manifest"])).resolve()
    if not canonical.is_file():
        raise FileNotFoundError(f"canonical split manifest does not exist: {canonical}")
    return config, canonical


def _split_counts(split: DatasetSplit) -> dict[str, int]:
    return {"train": len(split.train), "val": len(split.val), "test": len(split.test)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_materialized(output: Path, split: DatasetSplit) -> None:
    for split_name, records in (("train", split.train), ("val", split.val), ("test", split.test)):
        expected_images = {record.image.name for record in records}
        expected_labels = {record.label.name for record in records}
        actual_images = {path.name for path in (output / "images" / split_name).iterdir() if path.is_file()}
        actual_labels = {path.name for path in (output / "labels" / split_name).iterdir() if path.is_file()}
        if actual_images != expected_images:
            raise ValueError(f"{split_name}: materialized image set does not match canonical split")
        if actual_labels != expected_labels:
            raise ValueError(f"{split_name}: materialized label set does not match canonical split")
        for record in records:
            image_path = output / "images" / split_name / record.image.name
            label_path = output / "labels" / split_name / record.label.name
            if _sha256(image_path) != _sha256(record.image):
                raise ValueError(f"{record.image.name}: materialized image hash mismatch")
            if _sha256(label_path) != _sha256(record.label):
                raise ValueError(f"{record.image.name}: materialized label hash mismatch")


def _validate_dataset_reads(scene_manifest: Path, incremental_manifest: Path) -> None:
    scene = MultiModalManifestDataset(scene_manifest, mode="classification")
    incremental = MultiModalManifestDataset(incremental_manifest, mode="detection")
    if not scene or not incremental:
        raise ValueError("generated downstream manifest is empty")
    for dataset in (scene, incremental):
        dataset[0]
        dataset[len(dataset) - 1]


def _temporary_peer_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=destination.suffix,
    )
    os.close(descriptor)
    return Path(temporary_name)


def _path_exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _vacant_backup_peer_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, backup_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.backup.",
        suffix=".bak",
    )
    os.close(descriptor)
    backup = Path(backup_name)
    backup.unlink()
    return backup


def _build_downstream_manifests_atomically(
    output: Path,
    scene_manifest: Path,
    incremental_manifest: Path,
) -> None:
    temporary_scene = _temporary_peer_path(scene_manifest)
    temporary_incremental = _temporary_peer_path(incremental_manifest)
    scene_backup: Path | None = None
    incremental_backup: Path | None = None
    scene_backed_up = False
    incremental_backed_up = False
    scene_existed = False
    incremental_existed = False

    def rollback_pair() -> None:
        nonlocal scene_backed_up, incremental_backed_up
        rollback_errors: list[BaseException] = []
        for destination, existed, backup, backed_up in (
            (scene_manifest, scene_existed, scene_backup, scene_backed_up),
            (
                incremental_manifest,
                incremental_existed,
                incremental_backup,
                incremental_backed_up,
            ),
        ):
            try:
                if backed_up:
                    assert backup is not None
                    backup.replace(destination)
                    if destination == scene_manifest:
                        scene_backed_up = False
                    else:
                        incremental_backed_up = False
                elif not existed:
                    destination.unlink(missing_ok=True)
            except BaseException as exc:
                rollback_errors.append(exc)
        if rollback_errors:
            preserved_backups = [
                str(backup)
                for backup, backed_up in (
                    (scene_backup, scene_backed_up),
                    (incremental_backup, incremental_backed_up),
                )
                if backup is not None and backed_up and _path_exists(backup)
            ]
            detail = (
                f"; backups preserved at {preserved_backups}"
                if preserved_backups
                else "; inspect both manifest destinations"
            )
            raise RuntimeError(f"failed to roll back downstream manifest pair{detail}") from rollback_errors[0]

    try:
        build_scene_manifest(output, temporary_scene, process_version="raw")
        build_incremental_manifest(output, temporary_incremental)
        _validate_dataset_reads(temporary_scene, temporary_incremental)

        scene_existed = _path_exists(scene_manifest)
        incremental_existed = _path_exists(incremental_manifest)
        scene_backup = _vacant_backup_peer_path(scene_manifest) if scene_existed else None
        incremental_backup = (
            _vacant_backup_peer_path(incremental_manifest)
            if incremental_existed
            else None
        )
        try:
            if scene_backup is not None:
                try:
                    scene_manifest.replace(scene_backup)
                finally:
                    scene_backed_up = _path_exists(scene_backup)
            if incremental_backup is not None:
                try:
                    incremental_manifest.replace(incremental_backup)
                finally:
                    incremental_backed_up = _path_exists(incremental_backup)

            temporary_scene.replace(scene_manifest)
            temporary_scene = None
            temporary_incremental.replace(incremental_manifest)
            temporary_incremental = None
            _validate_dataset_reads(scene_manifest, incremental_manifest)
        except BaseException:
            rollback_pair()
            raise

        if scene_backed_up:
            assert scene_backup is not None
            scene_backup.unlink()
            scene_backed_up = False
        if incremental_backed_up:
            assert incremental_backup is not None
            incremental_backup.unlink()
            incremental_backed_up = False
    finally:
        if temporary_scene is not None:
            temporary_scene.unlink(missing_ok=True)
        if temporary_incremental is not None:
            temporary_incremental.unlink(missing_ok=True)


def _preflight_bootstrap_paths(
    source: str | Path,
    config_path: str | Path,
    canonical: Path,
    output: str | Path,
    scene_manifest: str | Path,
    incremental_manifest: str | Path,
) -> tuple[Path, Path, Path, Path, Path]:
    source_path = Path(source).absolute()
    config_input = Path(config_path).absolute()
    output_path = Path(output).absolute()
    scene_path = Path(scene_manifest).absolute()
    incremental_path = Path(incremental_manifest).absolute()
    audit_manifest_path = output_path.parent / "data_manifest.csv"
    audit_report_path = output_path.parent / "label_check_report.md"
    if paths_overlap(source_path, output_path):
        raise ValueError(f"source and output trees overlap: source {source_path}, output {output_path}")

    protected_inputs = (
        ("config manifest", config_input),
        ("canonical manifest", canonical),
    )
    write_targets = (
        ("scene manifest", scene_path),
        ("incremental manifest", incremental_path),
        ("audit manifest", audit_manifest_path),
        ("audit report", audit_report_path),
    )
    for left_index, (left_role, left_path) in enumerate(write_targets):
        for right_role, right_path in write_targets[left_index + 1:]:
            if paths_overlap(left_path, right_path):
                raise ValueError(
                    f"write target path overlap: {left_role} {left_path}, "
                    f"{right_role} {right_path}"
                )

    for output_role, output_manifest in write_targets:
        for input_role, input_path in protected_inputs:
            if paths_overlap(output_manifest, input_path):
                raise ValueError(
                    f"write target path overlap: {output_role} {output_manifest}, "
                    f"{input_role} {input_path}"
                )
        if paths_overlap(output_manifest, source_path):
            raise ValueError(
                f"write target path overlap: {output_role} {output_manifest}, "
                f"source tree {source_path}"
            )
        if path_aliases_tree_member(output_manifest, source_path):
            raise ValueError(
                f"write target {output_role} {output_manifest} aliases source tree {source_path}"
            )
        if paths_overlap(output_manifest, output_path):
            raise ValueError(
                f"write target path overlap: {output_role} {output_manifest}, "
                f"output tree {output_path}"
            )
        if path_aliases_tree_member(output_manifest, output_path):
            raise ValueError(
                f"write target {output_role} {output_manifest} aliases output tree {output_path}"
            )
        for metadata_name in SUCCESS_METADATA_NAMES:
            metadata_path = output_path / metadata_name
            if paths_overlap(output_manifest, metadata_path):
                raise ValueError(
                    f"write target path overlap: {output_role} {output_manifest}, "
                    f"success metadata {metadata_path}"
                )
    return (
        output_path,
        scene_path,
        incremental_path,
        audit_manifest_path,
        audit_report_path,
    )


def bootstrap_local_data(
    source: str | Path,
    config_path: str | Path,
    output: str | Path,
    scene_manifest: str | Path,
    incremental_manifest: str | Path,
) -> dict[str, object]:
    """Verify source identity and materialize the repository's frozen split."""
    config, canonical = _load_config(config_path)
    (
        output_path,
        scene_path,
        incremental_path,
        audit_manifest_path,
        audit_report_path,
    ) = _preflight_bootstrap_paths(
        source,
        config_path,
        canonical,
        output,
        scene_manifest,
        incremental_manifest,
    )
    report = audit_dataset(source)
    if not report.valid:
        issue_codes = sorted({issue.code for issue in report.issues if issue.fatal})
        raise ValueError(f"source dataset audit failed: {issue_codes}")
    expected_classes = list(config["classes"])
    if report.classes != expected_classes:
        raise ValueError(f"classes mismatch: expected {expected_classes}, got {report.classes}")

    records, classes = load_records(source)
    group_span = int(config["group_span"])
    split = split_records_from_manifest(records, canonical, group_span=group_span)
    counts = _split_counts(split)
    expected_counts = {key: int(value) for key, value in dict(config["expected_counts"]).items()}
    if counts != expected_counts:
        raise ValueError(f"split counts mismatch: expected {expected_counts}, got {counts}")

    materialize_dataset(
        split,
        classes,
        output_path,
        seed=int(config["seed"]),
        group_span=group_span,
        split_version=str(config["version"]),
        canonical_manifest=str(config["canonical_manifest"]),
    )
    try:
        _validate_materialized(output_path, split)
        write_audit_outputs(report, audit_manifest_path, audit_report_path)
        _build_downstream_manifests_atomically(
            output_path,
            scene_path,
            incremental_path,
        )
    except BaseException:
        invalidate_success_metadata(output_path)
        raise

    return {
        "ok": True,
        "split_version": config["version"],
        "counts": counts,
        "hashes_verified": len(records),
        "output": str(output_path),
        "scene_manifest": str(scene_path),
        "incremental_manifest": str(incremental_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Initialize the frozen XA-202601 local data split")
    parser.add_argument("--source", type=Path, required=True, help="member-local restricted source dataset")
    parser.add_argument("--config", type=Path, default=Path("configs/data_split_v1.yaml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/yolo_dataset"))
    parser.add_argument("--scene-manifest", type=Path, default=Path("docs/scene_manifest.csv"))
    parser.add_argument("--incremental-manifest", type=Path, default=Path("docs/incremental_split_manifest.csv"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = bootstrap_local_data(
            args.source,
            args.config,
            args.output,
            args.scene_manifest,
            args.incremental_manifest,
        )
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
