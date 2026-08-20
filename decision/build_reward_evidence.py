"""Build leakage-safe decision rewards from frozen detector prediction JSONL."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence

from PIL import Image, UnidentifiedImageError

from common.contracts import Split
from data_pipeline.yolo_labels import YoloLabelError, parse_yolo_label
from decision.reward_artifacts import (
    CandidateProvenance,
    DecisionRewardArtifactError,
    DecisionRewardRecord,
    write_decision_reward_records,
)
from decision.reward_utility import DetectionBox, frame_f1_at_iou50


_CANDIDATE_IDS = ("det_ir", "det_sar")
_EXPECTED_PREDICTION_FIELDS = {
    "frame_id",
    "split",
    "source",
    "fold_id",
    "candidate_predictions",
    "candidate_provenance",
}


class RewardEvidenceBuildError(ValueError):
    """Raised when detector predictions cannot form auditable reward evidence."""


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _require_regular_file(path: Path, description: str) -> None:
    try:
        metadata = path.stat()
    except FileNotFoundError as exc:
        raise RewardEvidenceBuildError(f"missing {description}: {path}") from exc
    except OSError as exc:
        raise RewardEvidenceBuildError(f"cannot inspect {description}: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise RewardEvidenceBuildError(f"{description} is not a regular file: {path}")


def _read_canonical_manifest(path: Path) -> dict[str, dict[str, str]]:
    _require_regular_file(path, "canonical split manifest")
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {"filename", "split", "image_sha256", "label_sha256"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise RewardEvidenceBuildError(
                    "canonical split manifest requires filename, split, image_sha256, and label_sha256"
                )
            records: dict[str, dict[str, str]] = {}
            for row_number, row in enumerate(reader, start=2):
                filename = row.get("filename", "")
                split = row.get("split", "")
                image_sha256 = row.get("image_sha256", "")
                label_sha256 = row.get("label_sha256", "")
                if not filename or Path(filename).name != filename:
                    raise RewardEvidenceBuildError(
                        f"canonical split manifest line {row_number}: invalid filename"
                    )
                if split not in {member.value for member in Split}:
                    raise RewardEvidenceBuildError(
                        f"canonical split manifest line {row_number}: invalid split"
                    )
                if len(image_sha256) != 64 or any(character not in "0123456789abcdef" for character in image_sha256):
                    raise RewardEvidenceBuildError(
                        f"canonical split manifest line {row_number}: invalid image_sha256"
                    )
                if len(label_sha256) != 64 or any(character not in "0123456789abcdef" for character in label_sha256):
                    raise RewardEvidenceBuildError(
                        f"canonical split manifest line {row_number}: invalid label_sha256"
                    )
                frame_id = Path(filename).stem
                if not frame_id or frame_id in records:
                    raise RewardEvidenceBuildError(
                        f"canonical split manifest line {row_number}: duplicate or invalid frame_id"
                    )
                records[frame_id] = {
                    "filename": filename,
                    "split": split,
                    "image_sha256": image_sha256,
                    "label_sha256": label_sha256,
                }
    except UnicodeError as exc:
        raise RewardEvidenceBuildError("canonical split manifest is not valid UTF-8") from exc
    return records


def _read_prediction_rows(path: Path) -> tuple[Mapping[str, Any], ...]:
    _require_regular_file(path, "prediction JSONL")
    rows: list[Mapping[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeError as exc:
        raise RewardEvidenceBuildError("prediction JSONL is not valid UTF-8") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise RewardEvidenceBuildError(f"prediction JSONL line {line_number}: blank line")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: invalid JSON"
            ) from exc
        if not isinstance(value, Mapping) or set(value) != _EXPECTED_PREDICTION_FIELDS:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: unexpected fields"
            )
        rows.append(value)
    return tuple(rows)


def _validate_prediction_coverage(
    prediction_rows: Sequence[Mapping[str, Any]],
    canonical_records: Mapping[str, Mapping[str, str]],
) -> tuple[
    tuple[
        int,
        str,
        str,
        Mapping[str, str],
        dict[str, tuple[DetectionBox, ...]],
        dict[str, CandidateProvenance],
        Mapping[str, Any],
    ],
    ...,
]:
    expected_frame_ids = {
        frame_id
        for frame_id, record in canonical_records.items()
        if record["split"] in (Split.TRAIN.value, Split.VAL.value)
    }
    seen_frame_ids: set[str] = set()
    validated_rows: list[
        tuple[
            int,
            str,
            str,
            Mapping[str, str],
            dict[str, tuple[DetectionBox, ...]],
            dict[str, CandidateProvenance],
            Mapping[str, Any],
        ]
    ] = []

    for line_number, row in enumerate(prediction_rows, start=1):
        frame_id = row["frame_id"]
        split = row["split"]
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: frame_id must be a non-empty string"
            )
        if frame_id in seen_frame_ids:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: duplicate prediction frame_id: {frame_id}"
            )
        if split == Split.TEST.value:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: test predictions are forbidden"
            )
        if split not in (Split.TRAIN.value, Split.VAL.value):
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: split must be train or val"
            )
        canonical = canonical_records.get(frame_id)
        if canonical is None:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: frame_id is absent from canonical split manifest"
            )
        if canonical["split"] == Split.TEST.value:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: canonical test frame is forbidden"
            )
        if canonical["split"] != split:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: split does not match canonical split"
            )
        candidates = _parse_candidate_predictions(
            row["candidate_predictions"], line_number=line_number
        )
        provenance = _parse_provenance(row["candidate_provenance"], line_number=line_number)
        seen_frame_ids.add(frame_id)
        validated_rows.append(
            (line_number, frame_id, split, canonical, candidates, provenance, row)
        )

    if seen_frame_ids != expected_frame_ids:
        missing = sorted(expected_frame_ids - seen_frame_ids)
        extra = sorted(seen_frame_ids - expected_frame_ids)
        raise RewardEvidenceBuildError(
            "prediction frame_id coverage mismatch: "
            f"missing={missing}, extra={extra}"
        )
    return tuple(validated_rows)


def _parse_provenance(value: object, *, line_number: int) -> dict[str, CandidateProvenance]:
    if not isinstance(value, Mapping) or set(value) != set(_CANDIDATE_IDS):
        raise RewardEvidenceBuildError(
            f"prediction JSONL line {line_number}: candidate_provenance must contain det_ir and det_sar"
        )
    try:
        return {
            candidate_id: CandidateProvenance.from_dict(value[candidate_id])
            for candidate_id in _CANDIDATE_IDS
        }
    except DecisionRewardArtifactError as exc:
        raise RewardEvidenceBuildError(
            f"prediction JSONL line {line_number}: invalid candidate provenance: {exc}"
        ) from exc


def _parse_candidate_predictions(
    value: object, *, line_number: int
) -> dict[str, tuple[DetectionBox, ...]]:
    if not isinstance(value, Mapping) or set(value) != set(_CANDIDATE_IDS):
        raise RewardEvidenceBuildError(
            f"prediction JSONL line {line_number}: candidate_predictions must contain det_ir and det_sar"
        )

    parsed: dict[str, tuple[DetectionBox, ...]] = {}
    for candidate_id in _CANDIDATE_IDS:
        candidate = value[candidate_id]
        if not isinstance(candidate, Mapping) or set(candidate) != {"boxes", "scores", "labels"}:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: candidate {candidate_id} has invalid fields"
            )
        boxes = candidate["boxes"]
        scores = candidate["scores"]
        labels = candidate["labels"]
        if not all(isinstance(items, list) for items in (boxes, scores, labels)):
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: candidate {candidate_id} fields must be arrays"
            )
        if not len(boxes) == len(scores) == len(labels):
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: candidate {candidate_id} boxes/scores/labels length mismatch"
            )
        try:
            parsed[candidate_id] = tuple(
                DetectionBox(label=label, score=score, box=tuple(box))
                for box, score, label in zip(boxes, scores, labels)
            )
        except (TypeError, ValueError) as exc:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: candidate {candidate_id} contains invalid box data"
            ) from exc
    return parsed


def _read_targets(dataset_root: Path, record: Mapping[str, str]) -> tuple[DetectionBox, ...]:
    split = record["split"]
    filename = record["filename"]
    frame_id = Path(filename).stem
    image_path = dataset_root / "images" / split / filename
    label_path = dataset_root / "labels" / split / f"{frame_id}.txt"
    _require_regular_file(image_path, "canonical image")
    _require_regular_file(label_path, "canonical label")
    if _sha256(image_path) != record["image_sha256"]:
        raise RewardEvidenceBuildError(f"canonical image SHA256 mismatch: {image_path}")
    if _sha256(label_path) != record["label_sha256"]:
        raise RewardEvidenceBuildError(f"canonical label SHA256 mismatch: {label_path}")
    try:
        with Image.open(image_path) as image:
            width, height = image.size
    except (OSError, UnidentifiedImageError) as exc:
        raise RewardEvidenceBuildError(f"cannot read canonical image: {image_path}") from exc
    if width <= 0 or height <= 0:
        raise RewardEvidenceBuildError(f"canonical image has invalid size: {image_path}")
    try:
        yolo_boxes = parse_yolo_label(label_path)
    except YoloLabelError as exc:
        raise RewardEvidenceBuildError(f"invalid canonical YOLO label: {exc}") from exc

    targets: list[DetectionBox] = []
    for yolo_box in yolo_boxes:
        if not (
            0.0 <= yolo_box.x_center <= 1.0
            and 0.0 <= yolo_box.y_center <= 1.0
            and 0.0 < yolo_box.width <= 1.0
            and 0.0 < yolo_box.height <= 1.0
            and 0.0 <= yolo_box.x_center - yolo_box.width / 2.0
            and yolo_box.x_center + yolo_box.width / 2.0 <= 1.0
            and 0.0 <= yolo_box.y_center - yolo_box.height / 2.0
            and yolo_box.y_center + yolo_box.height / 2.0 <= 1.0
        ):
            raise RewardEvidenceBuildError(f"invalid normalized YOLO box: {label_path}")
        x1 = (yolo_box.x_center - yolo_box.width / 2.0) * width
        y1 = (yolo_box.y_center - yolo_box.height / 2.0) * height
        x2 = (yolo_box.x_center + yolo_box.width / 2.0) * width
        y2 = (yolo_box.y_center + yolo_box.height / 2.0) * height
        targets.append(DetectionBox(yolo_box.class_id, 1.0, (x1, y1, x2, y2)))
    return tuple(targets)


def _validate_safe_output_paths(
    output_paths: tuple[Path, ...],
    prediction_path: Path,
    split_manifest_path: Path,
    dataset_root: Path,
) -> None:
    resolved_inputs = {prediction_path.resolve(), split_manifest_path.resolve()}
    resolved_dataset_root = dataset_root.resolve()
    for output_path in output_paths:
        resolved_output = output_path.resolve()
        if resolved_output in resolved_inputs:
            raise RewardEvidenceBuildError("output path must not overwrite an input file")
        if resolved_output.is_relative_to(resolved_dataset_root):
            raise RewardEvidenceBuildError("output path must be outside the canonical dataset")


def build_reward_evidence(
    prediction_path: str | Path,
    split_manifest_path: str | Path,
    dataset_root: str | Path,
    output_path: str | Path,
) -> tuple[DecisionRewardRecord, ...]:
    """Convert frozen train/val detector predictions into standard reward evidence."""

    prediction_file = Path(prediction_path)
    manifest_file = Path(split_manifest_path)
    root = Path(dataset_root)
    output_file = Path(output_path)
    report_path = output_file.with_suffix(".report.json")
    _validate_safe_output_paths((output_file, report_path), prediction_file, manifest_file, root)
    canonical_records = _read_canonical_manifest(manifest_file)
    prediction_rows = _read_prediction_rows(prediction_file)
    validated_rows = _validate_prediction_coverage(prediction_rows, canonical_records)

    evidence: list[DecisionRewardRecord] = []
    split_counts = {"train": 0, "val": 0}
    for line_number, frame_id, split, canonical, candidates, provenance, row in validated_rows:
        targets = _read_targets(root, canonical)
        try:
            record = DecisionRewardRecord(
                frame_id=frame_id,
                split=split,
                source=row["source"],
                fold_id=row["fold_id"],
                candidate_utilities={
                    candidate_id: frame_f1_at_iou50(candidates[candidate_id], targets)
                    for candidate_id in _CANDIDATE_IDS
                },
                candidate_provenance=provenance,
            )
        except DecisionRewardArtifactError as exc:
            raise RewardEvidenceBuildError(
                f"prediction JSONL line {line_number}: invalid reward evidence metadata: {exc}"
            ) from exc
        evidence.append(record)
        split_counts[split] += 1

    try:
        validated = write_decision_reward_records(output_file, evidence)
    except DecisionRewardArtifactError as exc:
        raise RewardEvidenceBuildError(f"cannot write reward evidence: {exc}") from exc
    report = {
        "status": "ok",
        "input_count": len(prediction_rows),
        "train_count": split_counts["train"],
        "val_count": split_counts["val"],
        "test_used": False,
        "input_files": {
            "prediction_jsonl_sha256": _sha256(prediction_file),
            "split_manifest_csv_sha256": _sha256(manifest_file),
        },
        "output_files": {"reward_evidence_jsonl_sha256": _sha256(output_file)},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return validated


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build train/val decision rewards from frozen detector predictions.",
        allow_abbrev=False,
    )
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        records = build_reward_evidence(
            args.predictions, args.split_manifest, args.dataset, args.output
        )
    except RewardEvidenceBuildError as exc:
        parser.error(str(exc))
    print(json.dumps({"ok": True, "records": len(records), "output": str(args.output)}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
