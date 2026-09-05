"""Evaluate the frozen binary IR/SAR routing classifier on the formal test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from data_pipeline.dataset import MultiModalManifestDataset
from scene_understanding.experiment import _sha256
from scene_understanding.model import load_scene_weights
from scene_understanding.preprocessing import build_scene_evaluation_transform
from scene_understanding.sensor_experiment import (
    SensorExperimentConfig,
    SensorExperimentError,
    load_sensor_config,
    sensor_provenance,
    validate_sensor_manifest,
)
from scene_understanding.sensor_model import build_sensor_model


_SENSOR_CLASS_TO_INDEX = {"IR": 0, "SAR": 1}
_LOW_CONFIDENCE_THRESHOLD = 0.75


def build_formal_sensor_test_loader(config: SensorExperimentConfig) -> DataLoader:
    """Build the deterministic 106-sample sensor test loader from frozen metadata."""
    validate_sensor_manifest(config)
    dataset = MultiModalManifestDataset(
        config.manifest_path,
        mode="classification",
        transform=build_scene_evaluation_transform(),
        classification_target_column="sensor_type",
        class_to_index=_SENSOR_CLASS_TO_INDEX,
    )
    test_indices = [
        index for index, row in enumerate(dataset.rows) if row.get("split") == "test"
    ]
    if len(test_indices) != 106:
        raise SensorExperimentError("formal sensor test split is incomplete")
    return DataLoader(
        Subset(dataset, test_indices),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )


def _read_model_spec(config: SensorExperimentConfig, weight_sha256: str) -> None:
    try:
        raw = yaml.safe_load(config.model_spec_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SensorExperimentError(f"cannot read sensor model spec: {config.model_spec_path}") from exc
    if not isinstance(raw, Mapping):
        raise SensorExperimentError("sensor model spec must be a mapping")
    if raw.get("model_id") != config.model_id:
        raise SensorExperimentError("sensor model spec model_id does not match config")
    if raw.get("model_version") != config.model_version:
        raise SensorExperimentError("sensor model spec model_version does not match config")
    postprocess = raw.get("postprocess")
    if not isinstance(postprocess, Mapping) or postprocess.get("classes") != ["IR", "SAR"]:
        raise SensorExperimentError("sensor model spec postprocess.classes must be ['IR', 'SAR']")
    if raw.get("pytorch_weight_sha256") != weight_sha256:
        raise SensorExperimentError("sensor model spec pytorch_weight_sha256 does not match checkpoint sha256")


def _metrics(labels: list[int], predictions: list[int], confidences: list[float]) -> dict[str, object]:
    if not labels or len(labels) != len(predictions) or len(labels) != len(confidences):
        raise SensorExperimentError("formal sensor evaluation produced inconsistent sample counts")
    matrix = [[0, 0], [0, 0]]
    for label, prediction in zip(labels, predictions):
        if label not in (0, 1) or prediction not in (0, 1):
            raise SensorExperimentError("formal sensor evaluation produced an invalid class index")
        matrix[label][prediction] += 1
    sample_count = len(labels)
    recalls = {
        "IR": matrix[0][0] / sum(matrix[0]) if sum(matrix[0]) else 0.0,
        "SAR": matrix[1][1] / sum(matrix[1]) if sum(matrix[1]) else 0.0,
    }
    low_confidence_count = sum(value < _LOW_CONFIDENCE_THRESHOLD for value in confidences)
    return {
        "accuracy": sum(label == prediction for label, prediction in zip(labels, predictions)) / sample_count,
        "confusion_matrix": matrix,
        "per_class_recall": recalls,
        "low_confidence": {
            "threshold": _LOW_CONFIDENCE_THRESHOLD,
            "count": low_confidence_count,
            "rate": low_confidence_count / sample_count,
        },
    }


def evaluate_formal_sensor(
    config: SensorExperimentConfig,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    """Evaluate the frozen sensor checkpoint and write its strict JSON evidence report."""
    if not config.weight_path.is_file():
        raise SensorExperimentError(f"formal sensor weight does not exist: {config.weight_path}")
    if config.metrics_path.exists() and not overwrite:
        raise SensorExperimentError(f"formal sensor metrics already exist: {config.metrics_path}")
    weight_sha256 = _sha256(config.weight_path)
    _read_model_spec(config, weight_sha256)

    test_loader = build_formal_sensor_test_loader(config)
    device = torch.device(config.device)
    model = build_sensor_model().to(device)
    model.load_state_dict(load_scene_weights(config.weight_path, device=config.device))
    model.eval()

    labels: list[int] = []
    predictions: list[int] = []
    confidences: list[float] = []
    with torch.inference_mode():
        for batch in test_loader:
            images = batch["image"]
            targets = batch["target"]
            if not isinstance(images, torch.Tensor) or not isinstance(targets, torch.Tensor):
                raise SensorExperimentError("formal sensor loader must return tensor image and target values")
            logits = model(images.to(device))
            if logits.ndim != 2 or logits.shape[1] != 2 or logits.shape[0] != targets.shape[0]:
                raise SensorExperimentError("sensor logits must have shape [N, 2]")
            if not torch.isfinite(logits).all():
                raise SensorExperimentError("sensor logits contain non-finite values")
            probabilities = torch.softmax(logits, dim=1)
            if probabilities.shape != logits.shape:
                raise SensorExperimentError("sensor probabilities must have shape [N, 2]")
            if not torch.isfinite(probabilities).all():
                raise SensorExperimentError("sensor probabilities contain non-finite values")
            top_probabilities, batch_predictions = probabilities.max(dim=1)
            labels.extend(int(value) for value in targets.detach().cpu().reshape(-1).tolist())
            predictions.extend(int(value) for value in batch_predictions.detach().cpu().tolist())
            confidences.extend(float(value) for value in top_probabilities.detach().cpu().tolist())

    metrics = _metrics(labels, predictions, confidences)
    report: dict[str, object] = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "status": "formal_tested",
        "split": "test",
        "test_samples": len(labels),
        "classes": ["IR", "SAR"],
        "metrics": {"accuracy": float(metrics["accuracy"])},
        "confusion_matrix": metrics["confusion_matrix"],
        "per_class_recall": metrics["per_class_recall"],
        "low_confidence": metrics["low_confidence"],
        "weight_sha256": weight_sha256,
        "provenance": sensor_provenance(config),
    }
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.metrics_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="scene_understanding/configs/sensor_v1.yaml")
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args()
    report = evaluate_formal_sensor(
        load_sensor_config(args.config),
        overwrite=args.overwrite_artifacts,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
