"""Train the scene classifier from the canonical scene manifest."""

from __future__ import annotations

import argparse
import os
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from data_pipeline.dataset import MultiModalManifestDataset
from scene_understanding.model import build_scene_model


def set_scene_seed(seed: int) -> None:
    """Seed all random sources used by the training process."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_scene_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build train-only augmentation and deterministic evaluation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    return train_transform, evaluation_transform


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a four-class scene classifier.")
    parser.add_argument("--manifest", required=True, help="Path to scene_manifest.csv")
    parser.add_argument("--config", required=True, help="Path to training YAML")
    parser.add_argument("--output", required=True, help="Output model directory")
    parser.add_argument("--seed", type=int, default=20260705, help="Reproducible random seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override configured epochs")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    epochs = args.epochs if args.epochs is not None else int(config.get("epochs", 30))
    batch_size = int(config.get("batch_size", 16))
    learning_rate = float(config.get("learning_rate", 0.001))
    num_workers = int(config.get("num_workers", 0))
    device = torch.device(config.get("device", "cpu"))
    set_scene_seed(args.seed)

    print(f"config: {args.config}")
    print(f"manifest: {args.manifest}")
    print(f"output: {args.output}")
    print(f"seed: {args.seed}, epochs: {epochs}, batch_size: {batch_size}, device: {device}")

    train_transform, evaluation_transform = build_scene_transforms()
    train_full_dataset = MultiModalManifestDataset(
        args.manifest,
        mode="classification",
        transform=train_transform,
    )
    evaluation_full_dataset = MultiModalManifestDataset(
        args.manifest,
        mode="classification",
        transform=evaluation_transform,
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
    if not train_indices or not val_indices:
        raise ValueError("Scene manifest must contain non-empty train and val splits.")

    train_loader = DataLoader(
        Subset(train_full_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        Subset(evaluation_full_dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_scene_model(num_classes=4, input_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = float("-inf")
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(epochs):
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
        print(f"epoch {epoch + 1}/{epochs}: loss={total_loss:.4f}, val_accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state_dict = deepcopy(model.state_dict())

    if best_state_dict is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    os.makedirs(args.output, exist_ok=True)
    model_path = os.path.join(args.output, "model.pth")
    torch.save(best_state_dict, model_path)
    print(f"best_val_accuracy={best_accuracy:.4f}")
    print(f"saved={model_path}")


if __name__ == "__main__":
    main()
