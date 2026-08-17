"""Run the frozen-test route comparison for rule_decision_v1 and decision_v1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.contracts import ImageInput, SensorType
from common.errors import AgentError, ConfigError
from data_pipeline.yolo_labels import YoloLabelError, parse_yolo_label
from decision.rule_based import RuleBasedPlanner
from decision.strategy_ablation import (
    GroundTruthBox,
    calculate_map50,
    evaluate_strategy_routes,
    run_routed_detections,
    write_strategy_ablation_outputs,
)
from pipeline.formal import REPOSITORY_ROOT, build_formal_pipeline, load_formal_image_input


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_canonical_test_items(
    dataset_root: str | Path,
    *,
    base_manifest_path: str | Path = REPOSITORY_ROOT / "docs" / "base_split_manifest.csv",
) -> list[ImageInput]:
    """Load test frames only after matching their frozen image hashes."""
    root = Path(dataset_root).resolve()
    manifest = Path(base_manifest_path).resolve()
    if not manifest.is_file():
        raise ConfigError(f"canonical base manifest does not exist: {manifest}")
    required_fields = {"filename", "split", "sensor_type", "image_sha256"}
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not required_fields.issubset(reader.fieldnames or ()):
            raise ConfigError("canonical base manifest has missing required fields")
        rows = sorted(
            (row for row in reader if row.get("split") == "test"),
            key=lambda row: row["filename"],
        )
    if not rows:
        raise ConfigError("canonical base manifest has no test rows")

    items = []
    for row in rows:
        filename = row.get("filename")
        expected_sha = row.get("image_sha256")
        sensor_text = row.get("sensor_type")
        if not all(isinstance(value, str) and value for value in (filename, expected_sha, sensor_text)):
            raise ConfigError("canonical base manifest has an invalid test row")
        image_path = root / "images" / "test" / filename
        if not image_path.is_file():
            raise ConfigError(f"canonical test image does not exist: {image_path}")
        if _sha256(image_path) != expected_sha:
            raise ConfigError(f"canonical test image hash mismatch: {filename}")
        try:
            sensor = SensorType(sensor_text)
        except ValueError as exc:
            raise ConfigError(f"canonical test row has unsupported sensor_type: {sensor_text!r}") from exc
        if sensor is SensorType.UNKNOWN:
            raise ConfigError("canonical test rows must identify IR or SAR")
        items.append(load_formal_image_input(image_path, sensor))
    return items


def load_canonical_class_ids(
    config_path: str | Path = REPOSITORY_ROOT / "configs" / "data_split_v1.yaml",
) -> tuple[int, ...]:
    """Read the only canonical class order instead of repeating class names."""
    path = Path(config_path).resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read canonical class config: {path}") from exc
    classes = raw.get("classes") if isinstance(raw, dict) else None
    if not isinstance(classes, list) or not classes or any(
        not isinstance(name, str) or not name.strip() for name in classes
    ):
        raise ConfigError("canonical class config must contain non-empty classes")
    return tuple(range(len(classes)))


def load_canonical_test_targets(
    dataset_root: str | Path,
    items: Sequence[ImageInput],
    *,
    class_ids: Sequence[int],
) -> dict[str, tuple[GroundTruthBox, ...]]:
    """Read test labels only after all models and strategies are frozen."""
    root = Path(dataset_root).resolve()
    class_count = len(class_ids)
    if class_count <= 0:
        raise ConfigError("canonical class IDs must not be empty")
    targets: dict[str, tuple[GroundTruthBox, ...]] = {}
    for item in items:
        label_path = root / "labels" / "test" / f"{item.meta.frame_id}.txt"
        try:
            boxes = parse_yolo_label(label_path, class_count=class_count)
        except (YoloLabelError, OSError, ValueError) as exc:
            raise ConfigError(f"cannot read canonical test label: {label_path}") from exc
        width, height = item.meta.width, item.meta.height
        targets[item.meta.frame_id] = tuple(
            GroundTruthBox(
                label=box.class_id,
                box=(
                    (box.x_center - box.width / 2.0) * width,
                    (box.y_center - box.height / 2.0) * height,
                    (box.x_center + box.width / 2.0) * width,
                    (box.y_center + box.height / 2.0) * height,
                ),
            )
            for box in boxes
        )
    return targets


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare the fixed rule route with decision_v1 on the frozen canonical test split."
    )
    parser.add_argument("--dataset", type=Path, default=Path("artifacts") / "yolo_dataset")
    parser.add_argument("--registry", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts") / "runs" / "strategy_ablation_v1" / "strategy_ablation.csv",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("docs") / "metrics" / "strategy_ablation_v1.json",
    )
    args = parser.parse_args(argv)
    try:
        pipeline = build_formal_pipeline(registry_path=args.registry, device=args.device)
        items = load_canonical_test_items(args.dataset)
        class_ids = load_canonical_class_ids()
        rows = evaluate_strategy_routes(
            items,
            scene_analyzer=pipeline.scene_analyzer,
            quality_estimator=pipeline.quality_estimator,
            planners={
                "rule_decision_v1": RuleBasedPlanner(),
                "decision_v1": pipeline.decision_engine,
            },
        )
        targets = load_canonical_test_targets(args.dataset, items, class_ids=class_ids)
        detections_by_policy = run_routed_detections(
            rows,
            {item.meta.frame_id: item for item in items},
            detector_resolver=pipeline.detector_router.resolve,
        )
        detection_metrics: dict[str, dict[str, object]] = {}
        for policy_id, predictions in detections_by_policy.items():
            metric = calculate_map50(predictions, targets, class_ids=class_ids)
            metric["detector_model_versions"] = sorted(
                {detection.model_version for detection in predictions.values()}
            )
            detection_metrics[policy_id] = metric
        report = write_strategy_ablation_outputs(
            rows,
            csv_path=args.output,
            metrics_path=args.metrics,
            detection_metrics=detection_metrics,
        )
    except (AgentError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "test_frames": len(items),
                "output": str(args.output),
                "metrics": str(args.metrics),
                "summary": report["summary"],
                "detection_metric": report["detection_metric"],
                "map50": {
                    policy_id: metrics["map50"]
                    for policy_id, metrics in detection_metrics.items()
                },
            },
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
