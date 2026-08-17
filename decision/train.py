"""Train the learned detector-request policy without reading the test split."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split
from decision.experiment import (
    DecisionExperimentConfig,
    DecisionExperimentError,
    load_decision_config,
)
from decision.model import DecisionPolicyNetwork, build_decision_features, policy_target_for_sensor
from decision.quality_baseline import BasicQualityEstimator
from scene_understanding.adapter import PixelSceneAnalyzer
from scene_understanding.experiment import load_scene_config, validate_scene_manifest


def set_decision_seed(seed: int) -> None:
    """Seed every random source used by the CPU policy training run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_policy_rows(rows: list[dict[str, str]], split: str) -> list[dict[str, str]]:
    """Select exactly one permitted offline split; test is never a policy-training input."""
    if split not in {"train", "val"}:
        raise ValueError("decision policy rows may only use train or val")
    return [row for row in rows if row.get("split") == split]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decision_provenance(config: DecisionExperimentConfig) -> dict[str, object]:
    if not config.scene_model_path.is_file():
        raise DecisionExperimentError(
            f"formal scene weight does not exist: {config.scene_model_path}"
        )
    return {
        "config_sha256": _sha256(config.source_path),
        "scene_manifest_sha256": _sha256(config.scene_manifest_path),
        "scene_weight_sha256": _sha256(config.scene_model_path),
        "environment": {
            "torch": str(torch.__version__),
            "python": sys.version.split()[0],
        },
    }


def _read_scene_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            required = {"image_path", "split", "sensor_type", "process_version"}
            if not required.issubset(reader.fieldnames or ()):
                raise DecisionExperimentError("scene manifest has missing required fields")
            return list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DecisionExperimentError(f"cannot read scene manifest: {path}") from exc


def build_policy_dataset(config: DecisionExperimentConfig, split: str) -> TensorDataset:
    """Build features using only pixel scene output, quality statistics, and trusted sensor metadata."""
    if not config.scene_model_path.is_file():
        raise DecisionExperimentError(f"formal scene weight does not exist: {config.scene_model_path}")
    rows = select_policy_rows(_read_scene_rows(config.scene_manifest_path), split)
    if not rows:
        raise DecisionExperimentError(f"decision {split} split is empty")
    analyzer = PixelSceneAnalyzer(config.scene_model_path, device=config.device)
    quality_estimator = BasicQualityEstimator()
    feature_rows: list[torch.Tensor] = []
    targets: list[int] = []
    for row in rows:
        image_path = (config.scene_manifest_path.parent / row["image_path"]).resolve()
        try:
            with Image.open(image_path) as image:
                image_value = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise DecisionExperimentError(f"cannot read decision image: {image_path}") from exc
        sensor_type = SensorType(row["sensor_type"])
        frame_id = image_path.stem
        trace_id = f"decision_train_{frame_id}"
        item = ImageInput(
            meta=FrameMeta(
                frame_id=frame_id,
                image_path=image_path,
                label_path=None,
                sensor_type=sensor_type,
                scene_label=SceneLabel.UNKNOWN,
                split=Split(row["split"]),
                width=image_value.shape[1],
                height=image_value.shape[0],
                sha256=None,
                process_version=row["process_version"],
            ),
            image=image_value,
        )
        scene = analyzer.analyze(item, trace_id)
        quality = quality_estimator.assess(item, trace_id)
        feature_rows.append(build_decision_features(scene, quality))
        targets.append(policy_target_for_sensor(sensor_type))
    return TensorDataset(torch.stack(feature_rows), torch.tensor(targets, dtype=torch.long))


def train_decision_model(
    config: DecisionExperimentConfig,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    """Train from train, select the checkpoint on val, and write only local artifacts."""
    if config.weight_path.exists() and not overwrite:
        raise DecisionExperimentError(f"formal decision weight already exists: {config.weight_path}")
    if not config.scene_model_path.is_file():
        raise DecisionExperimentError(f"formal scene weight does not exist: {config.scene_model_path}")
    scene_config = load_scene_config("scene_understanding/configs/scene_v1.yaml")
    validate_scene_manifest(scene_config)
    set_decision_seed(config.seed)
    train_dataset = build_policy_dataset(config, "train")
    val_dataset = build_policy_dataset(config, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    device = torch.device(config.device)
    model = DecisionPolicyNetwork(config.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = float("-inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    for epoch in range(config.epochs):
        model.train()
        for features, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(features.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        correct = 0
        total = 0
        with torch.inference_mode():
            for features, labels in val_loader:
                predictions = model(features.to(device)).argmax(dim=1)
                correct += int((predictions.cpu() == labels).sum().item())
                total += labels.numel()
        accuracy = correct / total if total else 0.0
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state_dict = deepcopy(model.state_dict())
    if best_state_dict is None:
        raise RuntimeError("formal decision training did not produce a checkpoint")
    config.output_root.mkdir(parents=True, exist_ok=True)
    torch.save(best_state_dict, config.weight_path)
    report = {
        "model_id": config.model_id,
        "model_version": config.model_version,
        "status": "formal_val_tested",
        "split": "val",
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "routing_accuracy": best_accuracy,
        "seed": config.seed,
        "label_source": "known_sensor_to_modality_specific_expert",
        "detector_classes": list(config.detector_classes),
        "weight_sha256": _sha256(config.weight_path),
        "provenance": _decision_provenance(config),
    }
    config.metrics_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the frozen learned detector-request policy.")
    parser.add_argument(
        "--config",
        default="decision/configs/decision_v1.yaml",
        help="Formal decision configuration path.",
    )
    parser.add_argument("--overwrite-artifacts", action="store_true")
    args = parser.parse_args()
    report = train_decision_model(load_decision_config(args.config), overwrite=args.overwrite_artifacts)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
