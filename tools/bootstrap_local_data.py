"""Materialize the frozen team split from a member's verified source data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    DatasetSplit,
    load_records,
    materialize_dataset,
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
    if not isinstance(config["group_span"], int) or config["group_span"] <= 0:
        raise ValueError("group_span must be a positive integer")
    if not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")
    if not isinstance(config["classes"], list) or not all(isinstance(item, str) and item for item in config["classes"]):
        raise ValueError("classes must be a non-empty string list")
    counts = config["expected_counts"]
    if not isinstance(counts, dict) or set(counts) != {"train", "val", "test"}:
        raise ValueError("expected_counts must define train, val and test")
    if not all(isinstance(value, int) and value >= 0 for value in counts.values()):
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
        expected = {record.stem for record in records}
        image_stems = {path.stem for path in (output / "images" / split_name).iterdir() if path.is_file()}
        label_stems = {path.stem for path in (output / "labels" / split_name).iterdir() if path.is_file()}
        if image_stems != expected:
            raise ValueError(f"{split_name}: materialized image set does not match canonical split")
        if label_stems != expected:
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


def bootstrap_local_data(
    source: str | Path,
    config_path: str | Path,
    output: str | Path,
    scene_manifest: str | Path,
    incremental_manifest: str | Path,
) -> dict[str, object]:
    """Verify source identity and materialize the repository's frozen split."""
    config, canonical = _load_config(config_path)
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

    output_path = Path(output).resolve()
    scene_path = Path(scene_manifest).resolve()
    incremental_path = Path(incremental_manifest).resolve()
    materialize_dataset(
        split,
        classes,
        output_path,
        seed=int(config["seed"]),
        group_span=group_span,
        split_version=str(config["version"]),
        canonical_manifest=str(config["canonical_manifest"]),
    )
    _validate_materialized(output_path, split)
    write_audit_outputs(report, output_path.parent / "data_manifest.csv", output_path.parent / "label_check_report.md")
    build_scene_manifest(output_path, scene_path, process_version="raw")
    build_incremental_manifest(output_path, incremental_path)
    _validate_dataset_reads(scene_path, incremental_path)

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
