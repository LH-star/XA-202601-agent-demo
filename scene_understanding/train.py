"""Train the scene classifier from the canonical scene manifest."""

from __future__ import annotations

import argparse
import json
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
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
from scene_understanding.model import build_scene_model
from scene_understanding.preprocessing import (
    build_scene_evaluation_transform,
    build_scene_train_transform,
)


def set_scene_seed(seed: int) -> None:
    """Seed all random sources used by the training process."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_scene_transforms():
    """Build train-only augmentation and deterministic evaluation transforms."""
    return build_scene_train_transform(), build_scene_evaluation_transform()


def build_formal_scene_loaders(
    config: SceneExperimentConfig,
) -> tuple[DataLoader, DataLoader]:
    """Create the frozen train/validation loaders without ever exposing test samples."""
    validate_scene_manifest(config)
    train_transform, evaluation_transform = build_scene_transforms()
    scene_to_index = {label: index for index, label in enumerate(config.classes)}
    train_full_dataset = MultiModalManifestDataset(
        config.manifest_path,
        mode="classification",
        transform=train_transform,
        scene_to_index=scene_to_index,
    )
    evaluation_full_dataset = MultiModalManifestDataset(
        config.manifest_path,
        mode="classification",
        transform=evaluation_transform,
        scene_to_index=scene_to_index,
    )
    train_indices = [
        index
        for index, row in enumerate(train_full_dataset.rows)
        if row.get("split") == "train"
    ]
    val_indices = [
        index
        for index, row in enumerate(evaluation_full_dataset.rows)
        if row.get("split") == "val"
    ]
    if len(train_indices) != config.expected_split_counts["train"]:
        raise ValueError("formal scene training split is incomplete")
    if len(val_indices) != config.expected_split_counts["val"]:
        raise ValueError("formal scene validation split is incomplete")
    return (
        DataLoader(
            Subset(train_full_dataset, train_indices),
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            generator=torch.Generator().manual_seed(config.seed),
        ),
        DataLoader(
            Subset(evaluation_full_dataset, val_indices),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        ),
    )


def train_formal_scene(
    config: SceneExperimentConfig,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    """Train on the frozen train split and choose the checkpoint only on validation."""
    if config.weight_path.exists() and not overwrite:
        raise SceneExperimentError(f"formal scene weight already exists: {config.weight_path}")
    set_scene_seed(config.seed)
    train_loader, val_loader = build_formal_scene_loaders(config)
    device = torch.device(config.device)
    model = build_scene_model(num_classes=len(config.classes), input_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = float("-inf")
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["target"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["target"].to(device)
                predictions = model(images).argmax(dim=1)
                total += labels.size(0)
                correct += (predictions == labels).sum().item()
        accuracy = correct / total if total else 0.0
        print(f"epoch {epoch + 1}/{config.epochs}: loss={total_loss:.4f}, val_accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state_dict = deepcopy(model.state_dict())

    if best_state_dict is None:
        raise RuntimeError("formal scene training did not produce a checkpoint")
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
        "provenance": scene_provenance(config),
    }
    (config.output_root / "training_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the frozen formal scene classifier.")
    parser.add_argument(
        "--config",
        default="scene_understanding/configs/scene_v1.yaml",
        help="Formal scene configuration path.",
    )
    parser.add_argument(
        "--overwrite-artifacts",
        action="store_true",
        help="Explicitly replace the canonical model.pth and training report.",
    )
    args = parser.parse_args()
    config = load_scene_config(args.config)
    result = train_formal_scene(config, overwrite=args.overwrite_artifacts)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
