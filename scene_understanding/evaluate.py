"""Evaluate the formal scene classifier on the immutable test split."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset

from data_pipeline.dataset import MultiModalManifestDataset
from scene_understanding.experiment import (
    SceneExperimentConfig,
    SceneExperimentError,
    _sha256,
    load_scene_config,
    scene_provenance,
    validate_scene_manifest,
)
from scene_understanding.model import build_scene_model, load_scene_weights
from scene_understanding.preprocessing import build_scene_evaluation_transform


def build_formal_scene_test_loader(config: SceneExperimentConfig) -> DataLoader:
    """Create the deterministic test loader after validating the frozen manifest."""
    validate_scene_manifest(config)
    scene_to_index = {label: index for index, label in enumerate(config.classes)}
    dataset = MultiModalManifestDataset(
        config.manifest_path,
        mode="classification",
        transform=build_scene_evaluation_transform(),
        scene_to_index=scene_to_index,
    )
    test_indices = [
        index for index, row in enumerate(dataset.rows) if row.get("split") == "test"
    ]
    if len(test_indices) != config.expected_split_counts["test"]:
        raise SceneExperimentError("formal scene test split is incomplete")
    return DataLoader(
        Subset(dataset, test_indices),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )


def evaluate_formal_scene(
    config: SceneExperimentConfig,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    """Evaluate only the fixed test split and write a reproducible JSON report."""
    if not config.weight_path.is_file():
        raise SceneExperimentError(f"formal scene weight does not exist: {config.weight_path}")
    if config.metrics_path.exists() and not overwrite:
        raise SceneExperimentError(f"formal scene metrics already exist: {config.metrics_path}")
    test_loader = build_formal_scene_test_loader(config)
    device = torch.device(config.device)
    model = build_scene_model(num_classes=len(config.classes), input_channels=1).to(device)
    model.load_state_dict(load_scene_weights(config.weight_path, device=config.device))
    model.eval()

    all_labels: list[int] = []
    all_predictions: list[int] = []
    sensors: list[str] = []
    scenes: list[str] = []
    with torch.inference_mode():
        for batch in test_loader:
            labels = batch["target"].to(device)
            predictions = model(batch["image"].to(device)).argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            sensors.extend(str(value) for value in batch["sensor_type"])
            scenes.extend(str(value) for value in batch["scene_label"])

    if len(all_labels) != config.expected_split_counts["test"]:
        raise SceneExperimentError("formal scene evaluation did not consume the complete test split")
    grouped = defaultdict(lambda: {"correct": 0, "total": 0})
    for label, prediction, sensor, scene in zip(all_labels, all_predictions, sensors, scenes):
        group = grouped[f"{sensor}_{scene}"]
        group["total"] += 1
        group["correct"] += int(label == prediction)
    sensor_scene_metrics = {
        name: {
            "support": values["total"],
            "accuracy": values["correct"] / values["total"],
        }
        for name, values in sorted(grouped.items())
    }
    report: dict[str, object] = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "status": "formal_tested",
        "split": "test",
        "test_samples": len(all_labels),
        "dataset_version": config.data_version,
        "native_image_size": list(config.native_image_size),
        "model_input_size": list(config.input_size),
        "seed": config.seed,
        "classes": list(config.classes),
        "metrics": {
            "accuracy": float(accuracy_score(all_labels, all_predictions)),
            "macro_f1": float(f1_score(all_labels, all_predictions, average="macro")),
        },
        "confusion_matrix": confusion_matrix(
            all_labels,
            all_predictions,
            labels=list(range(len(config.classes))),
        ).tolist(),
        "sensor_scene_metrics": sensor_scene_metrics,
        "weight_sha256": _sha256(config.weight_path),
        "provenance": scene_provenance(config),
    }
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.metrics_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the frozen formal scene classifier.")
    parser.add_argument(
        "--config",
        default="scene_understanding/configs/scene_v1.yaml",
        help="Formal scene configuration path.",
    )
    parser.add_argument(
        "--overwrite-artifacts",
        action="store_true",
        help="Explicitly replace the canonical test metrics report.",
    )
    args = parser.parse_args()
    report = evaluate_formal_scene(
        load_scene_config(args.config),
        overwrite=args.overwrite_artifacts,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
