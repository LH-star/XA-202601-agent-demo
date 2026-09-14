"""Audit one R2-only incremental detector candidate without using official test data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import yaml

from incremental.candidate_audit import (
    CandidateAuditError,
    build_audit_report,
    old_class_prediction_drift,
    parse_r2_audit_data,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CandidateAuditError(f"unable to read metadata: {path}") from exc
    if not isinstance(value, dict):
        raise CandidateAuditError("candidate metadata must be a JSON object")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CandidateAuditError(f"unable to read incremental data config: {path}") from exc
    if not isinstance(value, dict):
        raise CandidateAuditError("incremental data config must be a YAML mapping")
    return value


def _read_image_list(path: Path) -> list[Path]:
    try:
        images = [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeError) as exc:
        raise CandidateAuditError(f"unable to read image list: {path}") from exc
    if not images:
        raise CandidateAuditError(f"image list is empty: {path}")
    missing = [item for item in images if not item.is_file()]
    if missing:
        raise CandidateAuditError(f"image list contains missing R2 image: {missing[0]}")
    return images


def _class_map50(metrics: Any) -> dict[int, float]:
    try:
        classes = list(metrics.box.ap_class_index)
        values = list(metrics.box.ap50)
    except AttributeError as exc:
        raise CandidateAuditError("Ultralytics validation did not provide per-class AP50") from exc
    if len(classes) != len(values) or not classes:
        raise CandidateAuditError("Ultralytics validation returned incomplete per-class AP50")
    result: dict[int, float] = {}
    for class_id, value in zip(classes, values):
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise CandidateAuditError("Ultralytics validation returned an invalid AP50")
        result[int(class_id)] = score
    return result


def _prediction_tuples(result: Any) -> list[tuple[int, float, tuple[float, float, float, float]]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    classes = boxes.cls.tolist()
    scores = boxes.conf.tolist()
    coordinates = boxes.xyxy.tolist()
    shape = getattr(result, "orig_shape", None)
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise CandidateAuditError("prediction result has no original image shape")
    height, width = float(shape[0]), float(shape[1])
    output = []
    for class_id, score, box in zip(classes, scores, coordinates):
        if len(box) != 4 or not all(math.isfinite(float(item)) for item in box):
            raise CandidateAuditError("candidate prediction contains non-finite box coordinates")
        x1, y1, x2, y2 = (float(item) for item in box)
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 < x1 or y2 < y1:
            raise CandidateAuditError("candidate prediction box is outside the source image")
        if not math.isfinite(float(score)) or not 0.0 <= float(score) <= 1.0:
            raise CandidateAuditError("candidate prediction confidence is invalid")
        output.append((int(class_id), float(score), (x1, y1, x2, y2)))
    return output


def _predict(
    model: Any,
    images: Iterable[Path],
    *,
    imgsz: int,
    device: str,
    confidence: float,
    iou: float,
    max_det: int,
) -> list[list[tuple[int, float, tuple[float, float, float, float]]]]:
    results = model.predict(
        source=[str(path) for path in images],
        stream=True,
        imgsz=imgsz,
        device=device,
        conf=confidence,
        iou=iou,
        max_det=max_det,
        verbose=False,
    )
    return [_prediction_tuples(result) for result in results]


def _density_diagnostic(
    predictions: Iterable[Iterable[object]], *, confidence: float, iou: float, max_det: int
) -> dict[str, object]:
    counts = [len(items) for items in predictions]
    return {
        "confidence": confidence,
        "iou": iou,
        "max_det": max_det,
        "images_scanned": len(counts),
        "prediction_boxes_total": sum(counts),
        "prediction_boxes_max": max(counts, default=0),
        "candidate_saturated_images": sum(count >= max_det for count in counts),
        "images_at_or_above_250": sum(count >= 250 for count in counts),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--sensor", choices=("IR", "SAR"), required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="resolved incremental_data.yaml")
    parser.add_argument("--metadata", type=Path, required=True, help="candidate training_metadata.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--saturation-confidence", type=float, default=0.25)
    parser.add_argument("--saturation-iou", type=float, default=0.45)
    parser.add_argument("--diagnostic-confidence", type=float, default=0.001)
    parser.add_argument("--diagnostic-iou", type=float, default=0.7)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.output.exists() and not args.overwrite:
            raise CandidateAuditError(f"output already exists: {args.output}; pass --overwrite to replace it")
        for name, value in (
            ("saturation confidence", args.saturation_confidence),
            ("saturation IoU", args.saturation_iou),
            ("diagnostic confidence", args.diagnostic_confidence),
            ("diagnostic IoU", args.diagnostic_iou),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise CandidateAuditError(f"{name} must be within [0, 1]")
        for path in (args.candidate, args.teacher, args.data, args.metadata):
            if not path.is_file():
                raise CandidateAuditError(f"required audit input does not exist: {path}")
        metadata = _load_json(args.metadata)
        candidate_sha256 = _sha256(args.candidate)
        if metadata.get("checkpoint_sha256") != candidate_sha256:
            raise CandidateAuditError("candidate checkpoint hash does not match training metadata")
        data = _load_yaml(args.data)
        lists = parse_r2_audit_data(data, expected_sensor=args.sensor)
        train_images = _read_image_list(Path(lists["train"]))
        val_images = _read_image_list(Path(lists["val"]))
        if set(train_images) & set(val_images):
            raise CandidateAuditError("R2 training and validation image lists overlap")
        split = data["validation_split"]
        observed = split.get("val_class_ids") if isinstance(split, dict) else None
        if not isinstance(observed, list) or any(isinstance(item, bool) or not isinstance(item, int) for item in observed):
            raise CandidateAuditError("validation class IDs are missing from incremental data config")

        from ultralytics import YOLO

        candidate = YOLO(str(args.candidate))
        teacher = YOLO(str(args.teacher))
        validation_metrics = candidate.val(
            data=str(args.data), split="val", imgsz=args.imgsz, device=args.device,
            workers=0, verbose=False, plots=False, save_json=False,
        )
        class_map50 = _class_map50(validation_metrics)
        candidate_val = _predict(
            candidate, val_images, imgsz=args.imgsz, device=args.device,
            confidence=args.saturation_confidence, iou=args.saturation_iou, max_det=args.max_det,
        )
        teacher_val = _predict(
            teacher, val_images, imgsz=args.imgsz, device=args.device,
            confidence=args.saturation_confidence, iou=args.saturation_iou, max_det=args.max_det,
        )
        if len(candidate_val) != len(teacher_val) or len(candidate_val) != len(val_images):
            raise CandidateAuditError("candidate and teacher prediction counts do not match validation images")
        drift = sum(
            old_class_prediction_drift(teacher_items, candidate_items)
            for teacher_items, candidate_items in zip(teacher_val, candidate_val)
        ) / len(val_images)
        all_images = [*train_images, *val_images]
        formal_scan = _predict(
            candidate, all_images, imgsz=args.imgsz, device=args.device,
            confidence=args.saturation_confidence, iou=args.saturation_iou, max_det=args.max_det,
        )
        low_threshold_scan = _predict(
            candidate, all_images, imgsz=args.imgsz, device=args.device,
            confidence=args.diagnostic_confidence, iou=args.diagnostic_iou, max_det=args.max_det,
        )
        report = build_audit_report(
            candidate_id=args.candidate_id,
            sensor_type=args.sensor,
            metadata=metadata,
            class_map50=class_map50,
            observed_class_ids=set(observed),
            teacher_drift=drift,
            prediction_counts=[len(item) for item in formal_scan],
            max_det=args.max_det,
            saturation_policy={"confidence": args.saturation_confidence, "iou": args.saturation_iou},
            low_threshold_diagnostic=_density_diagnostic(
                low_threshold_scan,
                confidence=args.diagnostic_confidence,
                iou=args.diagnostic_iou,
                max_det=args.max_det,
            ),
        )
        report["inputs"] = {
            "candidate": str(args.candidate),
            "candidate_sha256": candidate_sha256,
            "teacher": str(args.teacher),
            "teacher_sha256": _sha256(args.teacher),
            "data": str(args.data),
            "metadata": str(args.metadata),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except CandidateAuditError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps({"ok": True, "output": args.output.as_posix(), "candidate_id": args.candidate_id}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
