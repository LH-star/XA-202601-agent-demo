"""Train sensor_v1 from frozen R1 manifest sensor labels only."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data_pipeline.dataset import MultiModalManifestDataset
from scene_understanding.experiment import _sha256
from scene_understanding.preprocessing import build_scene_evaluation_transform, build_scene_train_transform
from scene_understanding.sensor_experiment import (
    SensorExperimentConfig,
    SensorExperimentError,
    load_sensor_config,
    sensor_provenance,
    validate_sensor_manifest,
)
from scene_understanding.sensor_model import build_sensor_model
from scene_understanding.train import set_scene_seed


def build_formal_sensor_loaders(config: SensorExperimentConfig) -> tuple[DataLoader, DataLoader]:
    """Build deterministic train/validation loaders and never expose the test split."""
    validate_sensor_manifest(config)
    class_to_index = {label: index for index, label in enumerate(config.classes)}
    train_dataset = MultiModalManifestDataset(
        config.manifest_path,
        mode="classification",
        transform=build_scene_train_transform(),
        classification_target_column="sensor_type",
        class_to_index=class_to_index,
    )
    val_dataset = MultiModalManifestDataset(
        config.manifest_path,
        mode="classification",
        transform=build_scene_evaluation_transform(),
        classification_target_column="sensor_type",
        class_to_index=class_to_index,
    )
    train_indices = [index for index, row in enumerate(train_dataset.rows) if row.get("split") == "train"]
    val_indices = [index for index, row in enumerate(val_dataset.rows) if row.get("split") == "val"]
    if len(train_indices) != config.expected_split_counts["train"] or len(val_indices) != config.expected_split_counts["val"]:
        raise SensorExperimentError("sensor train/validation split is incomplete")
    return (
        DataLoader(Subset(train_dataset, train_indices), batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers, generator=torch.Generator().manual_seed(config.seed)),
        DataLoader(Subset(val_dataset, val_indices), batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers),
    )


def train_formal_sensor(config: SensorExperimentConfig, *, overwrite: bool = False) -> dict[str, object]:
    """Train and choose the binary model checkpoint using validation accuracy only."""
    if config.weight_path.exists() and not overwrite:
        raise SensorExperimentError(f"formal sensor weight already exists: {config.weight_path}")
    set_scene_seed(config.seed)
    train_loader, val_loader = build_formal_sensor_loaders(config)
    model = build_sensor_model().to(torch.device(config.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = float("-inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    for epoch in range(config.epochs):
        model.train()
        for batch in train_loader:
            images, labels = batch["image"].to(config.device), batch["target"].to(config.device)
            optimizer.zero_grad()
            criterion(model(images), labels).backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                images, labels = batch["image"].to(config.device), batch["target"].to(config.device)
                predictions = model(images).argmax(dim=1)
                total += labels.size(0)
                correct += int((predictions == labels).sum().item())
        accuracy = correct / total if total else 0.0
        print(f"epoch {epoch + 1}/{config.epochs}: val_accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy, best_state_dict = accuracy, deepcopy(model.state_dict())
    if best_state_dict is None:
        raise RuntimeError("formal sensor training did not produce a checkpoint")
    config.output_root.mkdir(parents=True, exist_ok=True)
    torch.save(best_state_dict, config.weight_path)
    report = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "split": "val",
        "best_accuracy": best_accuracy,
        "epochs": config.epochs,
        "seed": config.seed,
        "weight_sha256": _sha256(config.weight_path),
        "provenance": sensor_provenance(config),
    }
    (config.output_root / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="scene_understanding/configs/sensor_v1.yaml")
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args()
    print(json.dumps(train_formal_sensor(load_sensor_config(args.config), overwrite=args.overwrite_artifacts), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
