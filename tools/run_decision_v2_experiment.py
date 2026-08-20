"""Plan and execute the leakage-safe detector OOF workflow for Decision v2."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable, Sequence

from scene_understanding.group_validation import DevelopmentGroupFold, build_development_group_folds


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST_FIELDS = (
    "filename",
    "split",
    "group",
    "sensor_type",
    "scene_label",
    "image_sha256",
    "label_sha256",
)
_CANDIDATE_SENSORS = {"det_ir": "IR", "det_sar": "SAR"}
_DEVELOPMENT_SPLITS = {"train", "val"}


class DecisionV2OofError(ValueError):
    """Raised when OOF planning or execution would violate the offline boundary."""


@dataclass(frozen=True, slots=True)
class DetectorOofJob:
    """One model training and prediction job with immutable frame assignments."""

    job_id: str
    phase: str
    fold_id: str | None
    candidate_id: str
    sensor_type: str
    training_filenames: tuple[str, ...]
    prediction_filenames: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DecisionV2OofPlan:
    """Serializable plan for all detector jobs required by Decision v2 evidence."""

    output_root: Path
    manifest_path: Path
    manifest_sha256: str
    seed: int
    fold_count: int
    folds: tuple[DevelopmentGroupFold, ...]
    jobs: tuple[DetectorOofJob, ...]
    train_filenames: tuple[str, ...]
    val_filenames: tuple[str, ...]
    test_used: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "status": "dry_run_ready",
            "output_root": str(self.output_root),
            "manifest_path": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "seed": self.seed,
            "fold_count": self.fold_count,
            "candidate_ids": list(_CANDIDATE_SENSORS),
            "train_filenames": list(self.train_filenames),
            "val_filenames": list(self.val_filenames),
            "test_used": self.test_used,
            "folds": [asdict(fold) for fold in self.folds],
            "jobs": [asdict(job) for job in self.jobs],
        }


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != _MANIFEST_FIELDS:
                raise DecisionV2OofError("canonical manifest fields do not match base_split_v1")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DecisionV2OofError(f"cannot read canonical manifest: {path}") from exc
    if not rows:
        raise DecisionV2OofError("canonical manifest is empty")

    filenames: set[str] = set()
    for row in rows:
        if any(not isinstance(row.get(field), str) or not row[field] for field in _MANIFEST_FIELDS):
            raise DecisionV2OofError("canonical manifest contains an empty required field")
        if row["filename"] in filenames:
            raise DecisionV2OofError("canonical manifest contains duplicate filenames")
        filenames.add(row["filename"])
        if row["split"] not in _DEVELOPMENT_SPLITS | {"test"}:
            raise DecisionV2OofError("canonical manifest contains an unsupported split")
        if row["sensor_type"] not in set(_CANDIDATE_SENSORS.values()):
            raise DecisionV2OofError("canonical manifest contains an unsupported sensor_type")
        if len(row["image_sha256"]) != 64 or len(row["label_sha256"]) != 64:
            raise DecisionV2OofError("canonical manifest contains invalid SHA256 values")
    return rows


def _write_train_only_manifest(path: Path, rows: Sequence[dict[str, str]]) -> Path:
    train_rows = [row for row in rows if row["split"] == "train"]
    if not train_rows:
        raise DecisionV2OofError("canonical manifest has no train rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(train_rows)
    return path


def _candidate_training_filenames(
    filenames: Sequence[str], *, sensor_by_filename: dict[str, str], candidate_id: str
) -> tuple[str, ...]:
    expected_sensor = _CANDIDATE_SENSORS[candidate_id]
    selected = tuple(filename for filename in filenames if sensor_by_filename[filename] == expected_sensor)
    if not selected:
        raise DecisionV2OofError(f"{candidate_id} job has no {expected_sensor} training samples")
    return selected


def build_oof_experiment_plan(
    manifest_path: str | Path,
    *,
    output_root: str | Path,
    fold_count: int = 3,
    seed: int = 20260705,
) -> DecisionV2OofPlan:
    """Create train-only group folds and all required detector job assignments."""
    manifest = Path(manifest_path).resolve()
    root = Path(output_root).resolve()
    rows = _read_manifest(manifest)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    if not val_rows:
        raise DecisionV2OofError("canonical manifest has no val rows")
    sensor_by_filename = {row["filename"]: row["sensor_type"] for row in rows}
    filtered_manifest = _write_train_only_manifest(root / "train_only_manifest.csv", train_rows)
    folds = build_development_group_folds(filtered_manifest, fold_count=fold_count, seed=seed)

    jobs: list[DetectorOofJob] = []
    for fold in folds:
        fold_id = f"fold_{fold.fold_index}"
        for candidate_id, sensor_type in _CANDIDATE_SENSORS.items():
            jobs.append(
                DetectorOofJob(
                    job_id=f"{candidate_id}_{fold_id}",
                    phase="cross_fitted",
                    fold_id=fold_id,
                    candidate_id=candidate_id,
                    sensor_type=sensor_type,
                    training_filenames=_candidate_training_filenames(
                        fold.training_filenames,
                        sensor_by_filename=sensor_by_filename,
                        candidate_id=candidate_id,
                    ),
                    prediction_filenames=fold.validation_filenames,
                )
            )
    train_filenames = tuple(sorted(row["filename"] for row in train_rows))
    val_filenames = tuple(sorted(row["filename"] for row in val_rows))
    for candidate_id, sensor_type in _CANDIDATE_SENSORS.items():
        jobs.append(
            DetectorOofJob(
                job_id=f"{candidate_id}_full_train",
                phase="held_out_validation",
                fold_id=None,
                candidate_id=candidate_id,
                sensor_type=sensor_type,
                training_filenames=_candidate_training_filenames(
                    train_filenames,
                    sensor_by_filename=sensor_by_filename,
                    candidate_id=candidate_id,
                ),
                prediction_filenames=val_filenames,
            )
        )
    return DecisionV2OofPlan(
        output_root=root,
        manifest_path=manifest,
        manifest_sha256=_sha256(manifest),
        seed=seed,
        fold_count=fold_count,
        folds=folds,
        jobs=tuple(jobs),
        train_filenames=train_filenames,
        val_filenames=val_filenames,
    )


def _default_cuda_available() -> bool:
    try:
        import torch
    except ImportError as exc:
        raise DecisionV2OofError("PyTorch is required for Decision v2 OOF execution") from exc
    return bool(torch.cuda.is_available())


def _prepare_output_root(root: Path, *, overwrite_artifacts: bool) -> None:
    if root.exists() and any(root.iterdir()) and not overwrite_artifacts:
        raise DecisionV2OofError(
            f"experiment output already exists: {root}; pass --overwrite-artifacts"
        )
    root.mkdir(parents=True, exist_ok=True)


def run_decision_v2_experiment(
    dataset_root: str | Path,
    *,
    manifest_path: str | Path = REPOSITORY_ROOT / "docs" / "base_split_manifest.csv",
    output_root: str | Path = REPOSITORY_ROOT / "artifacts" / "runs" / "decision_v2_oof",
    fold_count: int = 3,
    seed: int = 20260705,
    execute: bool = False,
    overwrite_artifacts: bool = False,
    cuda_available: Callable[[], bool] = _default_cuda_available,
) -> DecisionV2OofPlan:
    """Write the plan now; execution is deliberately gated on CUDA availability."""
    del dataset_root
    root = Path(output_root).resolve()
    if execute and not cuda_available():
        raise DecisionV2OofError("CUDA is required for Decision v2 OOF execution; dry-run remains available")
    _prepare_output_root(root, overwrite_artifacts=overwrite_artifacts)
    plan = build_oof_experiment_plan(
        manifest_path,
        output_root=root,
        fold_count=fold_count,
        seed=seed,
    )
    (root / "plan.json").write_text(
        json.dumps(plan.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if execute:
        raise DecisionV2OofError("OOF execution has not been implemented yet")
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan or execute the Decision v2 detector OOF workflow.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=REPOSITORY_ROOT / "docs" / "base_split_manifest.csv")
    parser.add_argument("--output", type=Path, default=REPOSITORY_ROOT / "artifacts" / "runs" / "decision_v2_oof")
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fold-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = run_decision_v2_experiment(
            args.dataset,
            manifest_path=args.manifest,
            output_root=args.output,
            fold_count=args.fold_count,
            seed=args.seed,
            execute=args.execute,
            overwrite_artifacts=args.overwrite_artifacts,
        )
    except DecisionV2OofError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "plan": plan.to_dict()}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
