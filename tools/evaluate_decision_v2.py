"""Compare rule and Decision v2 routes on canonical validation data only."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError
import yaml

from common.contracts import (
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    ImageInput,
    SceneLabel,
    SensorType,
    Split,
)
from common.errors import ContractError
from common.interfaces import DecisionEngine, Detector, QualityEstimator, SceneAnalyzer
from data_pipeline.yolo_labels import YoloLabelError, parse_yolo_label
from decision.quality_baseline import BasicQualityEstimator
from decision.rule_based import RuleBasedPlanner
from decision.strategy_ablation import GroundTruthBox, calculate_map50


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
_CANDIDATE_IDS = ("det_ir", "det_sar")
_CSV_FIELDS = (
    "policy_id",
    "frame_id",
    "sensor_type",
    "scene_prediction",
    "requested_detector_id",
    "strategy_version",
)


class DecisionV2EvaluationError(ValueError):
    """Raised when validation-only candidate evaluation is not auditable."""


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_validation_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != _MANIFEST_FIELDS:
                raise DecisionV2EvaluationError("canonical manifest fields do not match base_split_v1")
            rows = [row for row in reader if row.get("split") == Split.VAL.value]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DecisionV2EvaluationError(f"cannot read canonical manifest: {path}") from exc
    if not rows:
        raise DecisionV2EvaluationError("canonical manifest has no validation rows")
    filenames: set[str] = set()
    for row in rows:
        if any(not isinstance(row.get(field), str) or not row[field] for field in _MANIFEST_FIELDS):
            raise DecisionV2EvaluationError("canonical val manifest contains an empty required field")
        filename = row["filename"]
        if Path(filename).name != filename or filename in filenames:
            raise DecisionV2EvaluationError("canonical val manifest contains an invalid or duplicate filename")
        filenames.add(filename)
        if row["sensor_type"] not in {sensor.value for sensor in (SensorType.IR, SensorType.SAR)}:
            raise DecisionV2EvaluationError("canonical val rows must declare IR or SAR sensor_type")
        if len(row["image_sha256"]) != 64 or len(row["label_sha256"]) != 64:
            raise DecisionV2EvaluationError("canonical val manifest contains invalid SHA256 values")
    return sorted(rows, key=lambda row: row["filename"])


def _load_validation_items(
    dataset_root: Path, rows: Sequence[dict[str, str]]
) -> tuple[dict[str, ImageInput], dict[str, tuple[GroundTruthBox, ...]]]:
    items: dict[str, ImageInput] = {}
    targets: dict[str, tuple[GroundTruthBox, ...]] = {}
    for row in rows:
        filename = row["filename"]
        frame_id = Path(filename).stem
        image_path = dataset_root / "images" / "val" / filename
        label_path = dataset_root / "labels" / "val" / f"{frame_id}.txt"
        if not image_path.is_file() or not label_path.is_file():
            raise DecisionV2EvaluationError(f"missing canonical val image or label: {filename}")
        if _sha256(image_path) != row["image_sha256"]:
            raise DecisionV2EvaluationError(f"canonical val image SHA256 mismatch: {filename}")
        if _sha256(label_path) != row["label_sha256"]:
            raise DecisionV2EvaluationError(f"canonical val label SHA256 mismatch: {filename}")
        try:
            image = np.asarray(Image.open(image_path).convert("L"))
        except (OSError, UnidentifiedImageError) as exc:
            raise DecisionV2EvaluationError(f"cannot read canonical val image: {filename}") from exc
        height, width = image.shape[:2]
        if height <= 0 or width <= 0:
            raise DecisionV2EvaluationError(f"canonical val image has invalid dimensions: {filename}")
        try:
            yolo_boxes = parse_yolo_label(label_path)
        except YoloLabelError as exc:
            raise DecisionV2EvaluationError(f"invalid canonical val label: {label_path}") from exc
        sensor = SensorType(row["sensor_type"])
        items[frame_id] = ImageInput(
            meta=FrameMeta(
                frame_id=frame_id,
                image_path=image_path.resolve(),
                label_path=label_path.resolve(),
                sensor_type=sensor,
                scene_label=SceneLabel.UNKNOWN,
                split=Split.VAL,
                width=width,
                height=height,
                sha256=row["image_sha256"],
                process_version="raw",
            ),
            image=image,
        )
        targets[frame_id] = tuple(
            GroundTruthBox(
                label=box.class_id,
                box=(
                    (box.x_center - box.width / 2.0) * width,
                    (box.y_center - box.height / 2.0) * height,
                    (box.x_center + box.width / 2.0) * width,
                    (box.y_center + box.height / 2.0) * height,
                ),
            )
            for box in yolo_boxes
        )
    return items, targets


def _class_ids() -> tuple[int, ...]:
    path = REPOSITORY_ROOT / "configs" / "data_split_v1.yaml"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DecisionV2EvaluationError(f"cannot read canonical class config: {path}") from exc
    classes = raw.get("classes") if isinstance(raw, dict) else None
    if not isinstance(classes, list) or not classes or any(
        not isinstance(value, str) or not value.strip() for value in classes
    ):
        raise DecisionV2EvaluationError("canonical class config must contain non-empty classes")
    return tuple(range(len(classes)))


def _verified_full_train_weights(run_root: Path, val_frame_ids: set[str]) -> dict[str, Path]:
    """Verify that val routes use the frozen full-train OOF weights listed in prediction provenance."""
    prediction_path = run_root / "detector_predictions.jsonl"
    if not prediction_path.is_file():
        raise DecisionV2EvaluationError(f"missing detector OOF predictions: {prediction_path}")
    try:
        rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DecisionV2EvaluationError("detector OOF predictions are not valid JSONL") from exc
    val_rows = [row for row in rows if isinstance(row, dict) and row.get("split") == "val"]
    if {row.get("frame_id") for row in val_rows} != val_frame_ids:
        raise DecisionV2EvaluationError("detector OOF prediction coverage does not match canonical val")
    expected_hashes: dict[str, str] = {}
    for row in val_rows:
        if row.get("source") != "held_out_validation" or row.get("fold_id") is not None:
            raise DecisionV2EvaluationError("validation predictions must be held_out_validation")
        provenance = row.get("candidate_provenance")
        if not isinstance(provenance, dict) or set(provenance) != set(_CANDIDATE_IDS):
            raise DecisionV2EvaluationError("validation predictions have invalid detector provenance")
        for candidate_id in _CANDIDATE_IDS:
            item = provenance[candidate_id]
            if not isinstance(item, dict):
                raise DecisionV2EvaluationError("validation detector provenance must be an object")
            if item.get("model_id") != f"{candidate_id}_full_train":
                raise DecisionV2EvaluationError("validation predictions must use full-train detector weights")
            model_sha = item.get("model_sha256")
            if not isinstance(model_sha, str) or len(model_sha) != 64:
                raise DecisionV2EvaluationError("validation detector provenance has an invalid model SHA256")
            existing = expected_hashes.setdefault(candidate_id, model_sha)
            if existing != model_sha:
                raise DecisionV2EvaluationError("validation detector provenance is inconsistent")
    weights = {
        candidate_id: run_root / "detector_models" / f"{candidate_id}_full_train" / "weights" / "last.pt"
        for candidate_id in _CANDIDATE_IDS
    }
    for candidate_id, weight_path in weights.items():
        if not weight_path.is_file() or _sha256(weight_path) != expected_hashes[candidate_id]:
            raise DecisionV2EvaluationError(f"full-train detector weight does not match provenance: {candidate_id}")
    return weights


def _default_components(run_root: Path, weights: Mapping[str, Path], *, device: str):
    scene_weight = REPOSITORY_ROOT / "artifacts" / "models" / "scene" / "scene_v1" / "model.pth"
    candidate_weight = run_root / "decision_v2_candidate" / "model.pth"
    if not scene_weight.is_file():
        raise DecisionV2EvaluationError(f"missing formal scene_v1 weight: {scene_weight}")
    if not candidate_weight.is_file():
        raise DecisionV2EvaluationError(f"missing candidate Decision v2 weight: {candidate_weight}")
    from decision.adapter import LearnedDecisionEngine
    from detection.yolo_backend import YoloDetector
    from scene_understanding.adapter import PixelSceneAnalyzer

    return (
        PixelSceneAnalyzer(scene_weight, device=device, model_version="scene_v1"),
        BasicQualityEstimator(),
        {
            "rule": RuleBasedPlanner(),
            "candidate": LearnedDecisionEngine(
                candidate_weight, device=device, model_version="decision_v2_candidate"
            ),
        },
        {
            candidate_id: YoloDetector(
                weight,
                detector_id=candidate_id,
                model_version=f"{candidate_id}_full_train",
                device=device,
                model_input_size=640,
            )
            for candidate_id, weight in weights.items()
        },
    )


def _require_identity(item: ImageInput, trace_id: str, result: object, name: str) -> None:
    if getattr(result, "frame_id", None) != item.meta.frame_id or getattr(result, "trace_id", None) != trace_id:
        raise ContractError(f"{name} identity does not match the validation input")


def evaluate_decision_v2(
    dataset_root: str | Path,
    *,
    run_root: str | Path,
    manifest_path: str | Path = REPOSITORY_ROOT / "docs" / "base_split_manifest.csv",
    device: str = "cpu",
    scene_analyzer: SceneAnalyzer | None = None,
    quality_estimator: QualityEstimator | None = None,
    planners: Mapping[str, DecisionEngine] | None = None,
    detectors: Mapping[str, Detector] | None = None,
) -> dict[str, object]:
    """Compare frozen rule/candidate policy routes on canonical val, never on test."""
    root = Path(dataset_root).resolve()
    run = Path(run_root).resolve()
    if not run.is_dir():
        raise DecisionV2EvaluationError(f"run root does not exist: {run}")
    rows = _read_validation_rows(Path(manifest_path).resolve())
    items, targets = _load_validation_items(root, rows)
    weights = _verified_full_train_weights(run, set(items))
    if any(value is None for value in (scene_analyzer, quality_estimator, planners, detectors)):
        scene_analyzer, quality_estimator, planners, detectors = _default_components(
            run, weights, device=device
        )
    assert scene_analyzer is not None and quality_estimator is not None
    assert planners is not None and detectors is not None
    if set(planners) != {"rule", "candidate"}:
        raise DecisionV2EvaluationError("planners must contain exactly rule and candidate")
    if set(detectors) != set(_CANDIDATE_IDS):
        raise DecisionV2EvaluationError("detectors must contain exactly det_ir and det_sar")

    detections: dict[str, dict[str, DetectionResult]] = {policy_id: {} for policy_id in planners}
    route_counts = {policy_id: {candidate_id: 0 for candidate_id in _CANDIDATE_IDS} for policy_id in planners}
    csv_rows: list[dict[str, str]] = []
    for frame_id, item in items.items():
        upstream_trace = f"decision_v2_val:{frame_id}"
        scene = scene_analyzer.analyze(item, upstream_trace)
        quality = quality_estimator.assess(item, upstream_trace)
        _require_identity(item, upstream_trace, scene, "scene")
        _require_identity(item, upstream_trace, quality, "quality")
        for policy_id, planner in planners.items():
            strategy = planner.plan(scene, quality)
            _require_identity(item, upstream_trace, strategy, "strategy")
            detector_id = strategy.detector_id
            if detector_id not in detectors:
                raise DecisionV2EvaluationError(
                    f"{policy_id} requested unsupported validation detector: {detector_id}"
                )
            trace_id = f"decision_v2_val:{policy_id}:{frame_id}"
            request = DetectionRequest(
                frame_id=frame_id,
                trace_id=trace_id,
                input_size=(item.meta.width, item.meta.height),
                conf_threshold=strategy.conf_threshold,
                nms_threshold=strategy.nms_threshold,
            )
            detection = detectors[detector_id].detect(item, request)
            _require_identity(item, trace_id, detection, "detection")
            detections[policy_id][frame_id] = detection
            route_counts[policy_id][detector_id] += 1
            csv_rows.append(
                {
                    "policy_id": policy_id,
                    "frame_id": frame_id,
                    "sensor_type": item.meta.sensor_type.value,
                    "scene_prediction": scene.scene_label.value,
                    "requested_detector_id": detector_id,
                    "strategy_version": strategy.strategy_version,
                }
            )
    class_ids = _class_ids()
    metrics = {
        policy_id: calculate_map50(policy_detections, targets, class_ids=class_ids)
        for policy_id, policy_detections in detections.items()
    }
    status = (
        "promotion_review_required"
        if metrics["candidate"]["map50"] > metrics["rule"]["map50"]
        else "candidate_not_promoted"
    )
    csv_path = run / "validation_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    report: dict[str, object] = {
        "status": status,
        "evaluation_split": "val",
        "test_used": False,
        "frame_count": len(items),
        "metrics": metrics,
        "route_counts": route_counts,
        "artifacts": {
            "detector_predictions_sha256": _sha256(run / "detector_predictions.jsonl"),
            "det_ir_full_train_sha256": _sha256(weights["det_ir"]),
            "det_sar_full_train_sha256": _sha256(weights["det_sar"]),
            "decision_v2_candidate_sha256": _sha256(run / "decision_v2_candidate" / "model.pth"),
        },
        "limitations": "Validation comparison only; no model registry or online Pipeline mutation occurs.",
    }
    report_path = run / "validation_comparison.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Decision v2 on canonical validation data only.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=REPOSITORY_ROOT / "docs" / "base_split_manifest.csv")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    try:
        report = evaluate_decision_v2(
            args.dataset,
            run_root=args.run_root,
            manifest_path=args.manifest,
            device=args.device,
        )
    except (ContractError, DecisionV2EvaluationError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "report": report}, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
