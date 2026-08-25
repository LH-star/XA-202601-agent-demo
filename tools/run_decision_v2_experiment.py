"""Plan and execute the leakage-safe detector OOF workflow for Decision v2."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Callable, Sequence

import yaml

from decision.build_reward_evidence import RewardEvidenceBuildError, build_reward_evidence
from decision.v2_experiment import (
    DecisionV2ExperimentError,
    FeatureProvider,
    load_decision_v2_config,
    train_decision_v2,
)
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
_MODEL_VERSION = "decision_v2_oof_1.0.0"
_DEFAULT_SCENE_WEIGHT = (
    REPOSITORY_ROOT / "artifacts" / "models" / "scene" / "scene_v1" / "model.pth"
)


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

    def summary(self) -> dict[str, object]:
        """Return the concise CLI view; the full frame assignment stays in plan.json."""
        return {
            "status": "dry_run_ready",
            "output_root": str(self.output_root),
            "manifest_sha256": self.manifest_sha256,
            "seed": self.seed,
            "fold_count": self.fold_count,
            "candidate_ids": list(_CANDIDATE_SENSORS),
            "train_count": len(self.train_filenames),
            "val_count": len(self.val_filenames),
            "job_count": len(self.jobs),
            "test_used": self.test_used,
            "plan_path": str(self.output_root / "plan.json"),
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
    if root.exists() and not root.is_dir():
        raise DecisionV2OofError(f"experiment output is not a directory: {root}")
    if root.exists() and any(root.iterdir()):
        if not overwrite_artifacts:
            raise DecisionV2OofError(
                f"experiment output already exists: {root}; pass --overwrite-artifacts"
            )
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)


def _load_stored_plan(path: Path) -> dict[str, object]:
    if path.is_symlink():
        raise DecisionV2OofError(f"stored OOF plan must not be a symbolic link: {path}")

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"duplicate JSON key: {key}")
            payload[key] = value
        return payload

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicate_keys,
        )
    except FileNotFoundError as exc:
        raise DecisionV2OofError(f"missing stored OOF plan: {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise DecisionV2OofError(f"cannot read stored OOF plan: {path}") from exc
    if not isinstance(payload, dict):
        raise DecisionV2OofError(f"stored OOF plan must be a JSON object: {path}")
    return payload


def _strict_json_equal(left: object, right: object) -> bool:
    """Compare decoded JSON without Python's bool/int equality coercion."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _strict_json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _strict_json_equal(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    return left == right


def _load_resume_inputs(
    root: Path,
    manifest_path: str | Path,
    *,
    fold_count: int,
    seed: int,
) -> tuple[DecisionV2OofPlan, Path]:
    if not root.is_dir():
        raise DecisionV2OofError(f"missing experiment output directory: {root}")
    stored_plan = _load_stored_plan(root / "plan.json")
    with TemporaryDirectory(prefix="decision-v2-resume-") as temporary_directory:
        expected_plan = build_oof_experiment_plan(
            manifest_path,
            output_root=Path(temporary_directory) / "expected",
            fold_count=fold_count,
            seed=seed,
        )
    expected_plan = replace(expected_plan, output_root=root)
    expected_payload = json.loads(
        json.dumps(expected_plan.to_dict(), ensure_ascii=False, allow_nan=False)
    )
    if not _strict_json_equal(stored_plan, expected_payload):
        raise DecisionV2OofError("stored OOF plan does not match current manifest or parameters")

    prediction_path = root / "detector_predictions.jsonl"
    if prediction_path.is_symlink():
        raise DecisionV2OofError(
            f"detector predictions must not be a symbolic link: {prediction_path}"
        )
    if not prediction_path.is_file():
        raise DecisionV2OofError(f"missing detector predictions: {prediction_path}")
    return expected_plan, prediction_path


def _validate_prediction_assignments(
    plan: DecisionV2OofPlan,
    prediction_path: Path,
) -> None:
    """Bind every prediction row to the exact split/source/fold in the frozen plan."""
    split_by_filename = {
        **{filename: "train" for filename in plan.train_filenames},
        **{filename: "val" for filename in plan.val_filenames},
    }
    expected_by_frame: dict[str, tuple[str, str, str | None]] = {}
    jobs_by_frame: dict[str, dict[str, DetectorOofJob]] = {}
    provenance_by_job: dict[str, dict[str, str]] = {}
    for job in plan.jobs:
        training_manifest = (
            plan.output_root / "detector_jobs" / job.job_id / "training_manifest.csv"
        )
        model_weight = (
            plan.output_root / "detector_models" / job.job_id / "weights" / "last.pt"
        )
        for artifact in (training_manifest, model_weight):
            if artifact.is_symlink() or not artifact.is_file():
                raise DecisionV2OofError(f"missing regular OOF job artifact: {artifact}")
            if not artifact.resolve().is_relative_to(plan.output_root.resolve()):
                raise DecisionV2OofError(f"OOF job artifact escapes the run root: {artifact}")
        provenance_by_job[job.job_id] = {
            "model_id": job.job_id,
            "model_sha256": _sha256(model_weight),
            "model_version": _MODEL_VERSION,
            "training_manifest_sha256": _sha256(training_manifest),
        }
        for filename in job.prediction_filenames:
            frame_id = Path(filename).stem
            expected = (split_by_filename[filename], job.phase, job.fold_id)
            existing = expected_by_frame.setdefault(frame_id, expected)
            if existing != expected:
                raise DecisionV2OofError(f"OOF plan has inconsistent prediction assignment: {frame_id}")
            frame_jobs = jobs_by_frame.setdefault(frame_id, {})
            if job.candidate_id in frame_jobs:
                raise DecisionV2OofError(f"OOF plan has duplicate candidate assignment: {frame_id}")
            frame_jobs[job.candidate_id] = job

    seen: set[str] = set()
    try:
        with prediction_path.open(encoding="utf-8") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                row = json.loads(raw_line)
                if not isinstance(row, dict):
                    raise DecisionV2OofError(
                        f"prediction JSONL line {line_number} must be an object"
                    )
                frame_id = row.get("frame_id")
                if not isinstance(frame_id, str) or frame_id in seen:
                    raise DecisionV2OofError(
                        f"prediction JSONL line {line_number} has invalid or duplicate frame_id"
                    )
                seen.add(frame_id)
                expected = expected_by_frame.get(frame_id)
                actual = (row.get("split"), row.get("source"), row.get("fold_id"))
                if expected is None or not _strict_json_equal(actual, expected):
                    raise DecisionV2OofError(
                        f"prediction assignment does not match OOF plan: {frame_id}"
                    )
                actual_provenance = row.get("candidate_provenance")
                expected_jobs = jobs_by_frame[frame_id]
                if not isinstance(actual_provenance, dict) or set(actual_provenance) != set(
                    expected_jobs
                ):
                    raise DecisionV2OofError(
                        f"prediction provenance does not match OOF job: {frame_id}"
                    )
                for candidate_id, job in expected_jobs.items():
                    if not _strict_json_equal(
                        actual_provenance[candidate_id], provenance_by_job[job.job_id]
                    ):
                        raise DecisionV2OofError(
                            f"prediction provenance does not match OOF job: "
                            f"{frame_id}/{candidate_id}"
                        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DecisionV2OofError(f"cannot validate detector predictions: {prediction_path}") from exc

    if seen != set(expected_by_frame):
        raise DecisionV2OofError("prediction assignment does not cover the OOF plan exactly")


def _read_class_names() -> list[str]:
    """Load the single canonical class list instead of duplicating it in the runner."""
    config_path = REPOSITORY_ROOT / "configs" / "data_split_v1.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DecisionV2OofError(f"cannot read canonical class config: {config_path}") from exc
    classes = config.get("classes") if isinstance(config, dict) else None
    if not isinstance(classes, list) or not classes or not all(
        isinstance(name, str) and name.strip() for name in classes
    ):
        raise DecisionV2OofError("canonical class config has no valid classes list")
    return list(classes)


def _dataset_paths(dataset_root: Path, row: dict[str, str]) -> tuple[Path, Path]:
    """Resolve a development image and label without admitting the canonical test split."""
    split = row["split"]
    if split not in _DEVELOPMENT_SPLITS:
        raise DecisionV2OofError("Decision v2 OOF workflow must not open canonical test files")
    filename = row["filename"]
    image_path = dataset_root / "images" / split / filename
    label_path = dataset_root / "labels" / split / f"{Path(filename).stem}.txt"
    return image_path, label_path


def _verify_development_dataset(dataset_root: Path, rows: Sequence[dict[str, str]]) -> None:
    """Check only train/val inputs against the canonical hashes before model work starts."""
    for row in rows:
        if row["split"] not in _DEVELOPMENT_SPLITS:
            continue
        image_path, label_path = _dataset_paths(dataset_root, row)
        if not image_path.is_file() or not label_path.is_file():
            raise DecisionV2OofError(f"missing development image or label for {row['filename']}")
        if _sha256(image_path) != row["image_sha256"]:
            raise DecisionV2OofError(f"development image SHA256 mismatch: {image_path}")
        if _sha256(label_path) != row["label_sha256"]:
            raise DecisionV2OofError(f"development label SHA256 mismatch: {label_path}")


def _write_detector_job_data(
    job: DetectorOofJob,
    *,
    dataset_root: Path,
    rows_by_filename: dict[str, dict[str, str]],
    job_root: Path,
    classes: Sequence[str],
) -> tuple[Path, str]:
    """Materialize a sensor-only train list and an auditable Ultralytics data file."""
    train_images: list[str] = []
    training_rows: list[dict[str, str]] = []
    for filename in job.training_filenames:
        row = rows_by_filename[filename]
        if row["sensor_type"] != job.sensor_type:
            raise DecisionV2OofError(f"{job.job_id} contains an unexpected sensor sample")
        image_path, _ = _dataset_paths(dataset_root, row)
        train_images.append(str(image_path.resolve()))
        training_rows.append(row)
    if not train_images:
        raise DecisionV2OofError(f"{job.job_id} has no training images")

    job_root.mkdir(parents=True, exist_ok=True)
    training_manifest_path = job_root / "training_manifest.csv"
    with training_manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(training_rows)
    training_manifest_sha256 = _sha256(training_manifest_path)
    train_list_path = job_root / "train.txt"
    train_list_path.write_text("\n".join(train_images) + "\n", encoding="utf-8")
    data_path = job_root / "data.yaml"
    data_path.write_text(
        yaml.safe_dump(
            {
                "path": str(job_root.resolve()),
                "train": str(train_list_path.resolve()),
                # Ultralytics accepts this field even though validation is explicitly disabled.
                "val": str(train_list_path.resolve()),
                "names": list(classes),
            },
            allow_unicode=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_path, training_manifest_sha256


def _as_list(value: Any, *, description: str) -> list[Any]:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        raise DecisionV2OofError(f"YOLO returned non-array {description}")
    return value


def _prediction_payload(result: Any) -> dict[str, list[Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return {"boxes": [], "scores": [], "labels": []}
    raw_boxes = _as_list(getattr(boxes, "xyxy", None), description="boxes.xyxy")
    raw_scores = _as_list(getattr(boxes, "conf", None), description="boxes.conf")
    raw_labels = _as_list(getattr(boxes, "cls", None), description="boxes.cls")
    if not len(raw_boxes) == len(raw_scores) == len(raw_labels):
        raise DecisionV2OofError("YOLO returned boxes, scores, and labels with different lengths")
    normalized_boxes: list[list[float]] = []
    normalized_scores: list[float] = []
    normalized_labels: list[int] = []
    for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
        if not isinstance(box, list) or len(box) != 4:
            raise DecisionV2OofError("YOLO returned an invalid xyxy box")
        try:
            numeric_box = [float(value) for value in box]
            numeric_score = float(score)
            numeric_label = int(label)
        except (TypeError, ValueError) as exc:
            raise DecisionV2OofError("YOLO returned non-numeric detection values") from exc
        if not all(value == value and abs(value) != float("inf") for value in numeric_box):
            raise DecisionV2OofError("YOLO returned non-finite box values")
        if not numeric_score == numeric_score or abs(numeric_score) == float("inf"):
            raise DecisionV2OofError("YOLO returned a non-finite confidence value")
        normalized_boxes.append(numeric_box)
        normalized_scores.append(numeric_score)
        normalized_labels.append(numeric_label)
    return {"boxes": normalized_boxes, "scores": normalized_scores, "labels": normalized_labels}


def execute_detector_oof_jobs(
    plan: DecisionV2OofPlan,
    dataset_root: str | Path,
    *,
    device: str,
    epochs: int,
    yolo_factory: Callable[[str], Any] | None = None,
) -> Path:
    """Train/predict the fixed OOF detector jobs and write complete train/val JSONL."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise DecisionV2OofError("epochs must be a positive integer")
    if not isinstance(device, str) or not device.strip():
        raise DecisionV2OofError("device must be a non-empty string")
    root = Path(dataset_root).resolve()
    rows = _read_manifest(plan.manifest_path)
    if _sha256(plan.manifest_path) != plan.manifest_sha256:
        raise DecisionV2OofError("canonical manifest changed after the OOF plan was created")
    _verify_development_dataset(root, rows)
    rows_by_filename = {row["filename"]: row for row in rows}
    classes = _read_class_names()
    if yolo_factory is None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DecisionV2OofError("Ultralytics is required for Decision v2 OOF execution") from exc
        yolo_factory = YOLO

    expected_filenames = set(plan.train_filenames) | set(plan.val_filenames)
    predictions: dict[str, dict[str, Any]] = {}
    model_root = plan.output_root / "detector_models"
    for job in plan.jobs:
        job_root = plan.output_root / "detector_jobs" / job.job_id
        data_path, training_manifest_sha256 = _write_detector_job_data(
            job,
            dataset_root=root,
            rows_by_filename=rows_by_filename,
            job_root=job_root,
            classes=classes,
        )
        trainer = yolo_factory("yolov8n.pt")
        trainer.train(
            data=str(data_path),
            epochs=epochs,
            imgsz=640,
            batch=4,
            workers=0,
            seed=plan.seed,
            device=device,
            project=str(model_root),
            name=job.job_id,
            exist_ok=False,
            val=False,
            save=True,
            verbose=False,
            deterministic=True,
        )
        weight_path = model_root / job.job_id / "weights" / "last.pt"
        if not weight_path.is_file():
            raise DecisionV2OofError(f"YOLO did not create fixed-epoch last.pt: {weight_path}")
        model_sha256 = _sha256(weight_path)
        predict_paths = [
            str(_dataset_paths(root, rows_by_filename[filename])[0].resolve())
            for filename in job.prediction_filenames
        ]
        inferencer = yolo_factory(str(weight_path))
        results = inferencer.predict(
            source=predict_paths,
            imgsz=640,
            conf=0.25,
            iou=0.45,
            device=device,
            save=False,
            verbose=False,
        )
        result_by_filename: dict[str, Any] = {}
        for result in results:
            result_path = Path(str(getattr(result, "path", "")))
            filename = result_path.name
            if filename not in job.prediction_filenames or filename in result_by_filename:
                raise DecisionV2OofError(f"YOLO returned an unexpected prediction path: {result_path}")
            result_by_filename[filename] = result
        if set(result_by_filename) != set(job.prediction_filenames):
            raise DecisionV2OofError(f"YOLO prediction coverage mismatch for {job.job_id}")
        source = "cross_fitted" if job.phase == "cross_fitted" else "held_out_validation"
        for filename in job.prediction_filenames:
            row = rows_by_filename[filename]
            existing = predictions.setdefault(
                filename,
                {
                    "frame_id": Path(filename).stem,
                    "split": row["split"],
                    "source": source,
                    "fold_id": job.fold_id,
                    "candidate_predictions": {},
                    "candidate_provenance": {},
                },
            )
            if (
                existing["split"] != row["split"]
                or existing["source"] != source
                or existing["fold_id"] != job.fold_id
                or job.candidate_id in existing["candidate_predictions"]
            ):
                raise DecisionV2OofError(f"duplicate or inconsistent OOF prediction for {filename}")
            existing["candidate_predictions"][job.candidate_id] = _prediction_payload(
                result_by_filename[filename]
            )
            existing["candidate_provenance"][job.candidate_id] = {
                "model_id": job.job_id,
                "model_sha256": model_sha256,
                "model_version": _MODEL_VERSION,
                "training_manifest_sha256": training_manifest_sha256,
            }

    if set(predictions) != expected_filenames:
        raise DecisionV2OofError("OOF output does not cover exactly canonical train and val frames")
    output_rows: list[dict[str, Any]] = []
    for filename in sorted(predictions):
        record = predictions[filename]
        if set(record["candidate_predictions"]) != set(_CANDIDATE_SENSORS):
            raise DecisionV2OofError(f"OOF output misses a candidate prediction for {filename}")
        if set(record["candidate_provenance"]) != set(_CANDIDATE_SENSORS):
            raise DecisionV2OofError(f"OOF output misses candidate provenance for {filename}")
        output_rows.append(record)
    prediction_path = plan.output_root / "detector_predictions.jsonl"
    prediction_path.write_text(
        "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    return prediction_path


def _write_candidate_config(plan: DecisionV2OofPlan) -> Path:
    """Copy the strict candidate config while keeping all generated files in this run root."""
    template_path = REPOSITORY_ROOT / "decision" / "configs" / "decision_v2.yaml"
    try:
        config = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DecisionV2OofError(f"cannot read Decision v2 config template: {template_path}") from exc
    if not isinstance(config, dict):
        raise DecisionV2OofError("Decision v2 config template must be a mapping")
    config["seed"] = plan.seed
    config["output_root"] = str((plan.output_root / "decision_v2_candidate").resolve())
    config_path = plan.output_root / "decision_v2_candidate.yaml"
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=False, sort_keys=False), encoding="utf-8"
    )
    return config_path


def _validate_downstream_output_paths(plan: DecisionV2OofPlan, prediction_path: Path) -> None:
    """Reject linked outputs before a recovery write can mutate another artifact."""
    output_files = (
        plan.output_root / "decision_v2_evidence.jsonl",
        plan.output_root / "decision_v2_evidence.report.json",
        plan.output_root / "decision_v2_candidate.yaml",
        plan.output_root / "run_report.json",
    )
    for output_path in output_files:
        if output_path.is_symlink():
            raise DecisionV2OofError(f"linked output is not allowed: {output_path}")
        if not output_path.exists() or not output_path.is_file():
            continue
        try:
            if output_path.samefile(prediction_path) or output_path.stat().st_nlink > 1:
                raise DecisionV2OofError(f"linked output is not allowed: {output_path}")
        except OSError as exc:
            raise DecisionV2OofError(f"cannot validate output file identity: {output_path}") from exc

    candidate_root = plan.output_root / "decision_v2_candidate"
    if candidate_root.is_symlink():
        raise DecisionV2OofError(f"linked output is not allowed: {candidate_root}")


def _write_run_report(
    plan: DecisionV2OofPlan,
    *,
    prediction_path: Path,
    evidence_path: Path,
    decision_report: dict[str, object],
) -> Path:
    """Publish one summary only after every constituent artifact is complete."""
    report = {
        "status": "candidate_not_promoted",
        "test_used": False,
        "seed": plan.seed,
        "fold_count": plan.fold_count,
        "manifest_sha256": plan.manifest_sha256,
        "prediction_sha256": _sha256(prediction_path),
        "reward_evidence_sha256": _sha256(evidence_path),
        "decision_candidate": decision_report,
        "next_step": "run validation-only comparison before any promotion review",
    }
    report_path = plan.output_root / "run_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report_path


def execute_decision_v2_workflow(
    plan: DecisionV2OofPlan,
    dataset_root: str | Path,
    *,
    device: str,
    epochs: int,
    yolo_factory: Callable[[str], Any] | None = None,
    feature_provider: FeatureProvider | None = None,
) -> Path:
    """Run OOF detectors, evidence construction, and candidate-only Decision v2 training."""
    if feature_provider is None and not _DEFAULT_SCENE_WEIGHT.is_file():
        raise DecisionV2OofError(
            "missing formal scene_v1 weight required by default Decision v2 features: "
            f"{_DEFAULT_SCENE_WEIGHT}"
        )
    prediction_path = execute_detector_oof_jobs(
        plan,
        dataset_root,
        device=device,
        epochs=epochs,
        yolo_factory=yolo_factory,
    )
    return execute_decision_v2_from_predictions(
        plan,
        dataset_root,
        prediction_path,
        feature_provider=feature_provider,
    )


def execute_decision_v2_from_predictions(
    plan: DecisionV2OofPlan,
    dataset_root: str | Path,
    prediction_path: str | Path,
    *,
    feature_provider: FeatureProvider | None = None,
) -> Path:
    """Build evidence and train the candidate from validated detector predictions."""

    prediction_path = Path(prediction_path)
    _validate_prediction_assignments(plan, prediction_path)
    _validate_downstream_output_paths(plan, prediction_path)
    evidence_path = plan.output_root / "decision_v2_evidence.jsonl"
    try:
        build_reward_evidence(prediction_path, plan.manifest_path, dataset_root, evidence_path)
        config = load_decision_v2_config(_write_candidate_config(plan))
        decision_report = train_decision_v2(
            config,
            evidence_path,
            feature_provider=feature_provider,
        )
    except (DecisionV2ExperimentError, RewardEvidenceBuildError) as exc:
        raise DecisionV2OofError(f"Decision v2 candidate workflow failed: {exc}") from exc
    return _write_run_report(
        plan,
        prediction_path=prediction_path,
        evidence_path=evidence_path,
        decision_report=decision_report,
    )


def run_decision_v2_experiment(
    dataset_root: str | Path,
    *,
    manifest_path: str | Path = REPOSITORY_ROOT / "docs" / "base_split_manifest.csv",
    output_root: str | Path = REPOSITORY_ROOT / "artifacts" / "runs" / "decision_v2_oof",
    fold_count: int = 3,
    seed: int = 20260705,
    device: str = "0",
    epochs: int = 10,
    execute: bool = False,
    resume_from_predictions: bool = False,
    overwrite_artifacts: bool = False,
    cuda_available: Callable[[], bool] = _default_cuda_available,
    yolo_factory: Callable[[str], Any] | None = None,
    feature_provider: FeatureProvider | None = None,
) -> DecisionV2OofPlan:
    """Plan, execute, or resume the leakage-safe Decision v2 OOF workflow."""
    root = Path(output_root).resolve()
    if resume_from_predictions and overwrite_artifacts:
        raise DecisionV2OofError("resume cannot be combined with overwrite_artifacts")
    if resume_from_predictions and execute:
        raise DecisionV2OofError("resume cannot be combined with execute")
    if resume_from_predictions:
        plan, prediction_path = _load_resume_inputs(
            root,
            manifest_path,
            fold_count=fold_count,
            seed=seed,
        )
        execute_decision_v2_from_predictions(
            plan,
            dataset_root,
            prediction_path,
            feature_provider=feature_provider,
        )
        return plan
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
        execute_decision_v2_workflow(
            plan,
            dataset_root,
            device=device,
            epochs=epochs,
            yolo_factory=yolo_factory,
            feature_provider=feature_provider,
        )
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Write only the immutable OOF plan (default).")
    mode.add_argument("--execute", action="store_true", help="Run GPU detector OOF training and Decision v2 training.")
    mode.add_argument(
        "--resume-from-predictions",
        action="store_true",
        help="Reuse validated detector_predictions.jsonl and continue after OOF prediction.",
    )
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = run_decision_v2_experiment(
            args.dataset,
            manifest_path=args.manifest,
            output_root=args.output,
            fold_count=args.fold_count,
            seed=args.seed,
            device=args.device,
            epochs=args.epochs,
            execute=args.execute,
            resume_from_predictions=args.resume_from_predictions,
            overwrite_artifacts=args.overwrite_artifacts,
        )
    except DecisionV2OofError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    result: dict[str, object] = {"ok": True, "plan": plan.summary()}
    report_path = plan.output_root / "run_report.json"
    if (args.execute or args.resume_from_predictions) and report_path.is_file():
        result["run_report"] = str(report_path)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
