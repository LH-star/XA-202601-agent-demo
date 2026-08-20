"""Leakage-safe candidate training for the reward-supervised decision v2 policy."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from typing import Callable, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split
from decision.model import DECISION_CLASSES, DECISION_FEATURE_DIM, DecisionPolicyNetwork, build_decision_features
from decision.quality_baseline import BasicQualityEstimator
from decision.reward_artifacts import (
    DecisionRewardArtifactError,
    DecisionRewardRecord,
    read_decision_reward_records,
)
from scene_understanding.adapter import PixelSceneAnalyzer


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CANDIDATE_MODEL_ID = "decision_v2_candidate"
_CANDIDATE_IDS = DECISION_CLASSES
_DEFAULT_SCENE_MANIFEST = REPOSITORY_ROOT / "docs" / "scene_manifest.csv"
_DEFAULT_SCENE_WEIGHT = REPOSITORY_ROOT / "artifacts" / "models" / "scene" / "scene_v1" / "model.pth"


class DecisionV2ExperimentError(ValueError):
    """Raised when candidate decision-v2 training violates its offline boundary."""


FeatureProvider = Callable[[DecisionRewardRecord], torch.Tensor]


@dataclass(frozen=True, slots=True)
class DecisionV2Config:
    """Strict candidate-only CPU training configuration."""

    source_path: Path
    model_id: str
    model_version: str
    seed: int
    output_root: Path
    training_split: str
    validation_split: str
    candidate_ids: tuple[str, str]
    feature_dim: int
    hidden_size: int
    epochs: int
    batch_size: int
    learning_rate: float
    device: str

    @property
    def weight_path(self) -> Path:
        return self.output_root / "model.pth"

    @property
    def report_path(self) -> Path:
        return self.output_root / "report.json"


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _required_text(raw: Mapping[str, object], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise DecisionV2ExperimentError(f"{field} must be a non-empty string")
    return value.strip()


def _positive_int(raw: Mapping[str, object], field: str, *, zero_allowed: bool = False) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise DecisionV2ExperimentError(f"{field} must be an integer")
    if value < 0 or (value == 0 and not zero_allowed):
        raise DecisionV2ExperimentError(f"{field} must be positive")
    return value


def _positive_float(raw: Mapping[str, object], field: str) -> float:
    value = raw.get(field)
    if isinstance(value, bool):
        raise DecisionV2ExperimentError(f"{field} must be finite and positive")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise DecisionV2ExperimentError(f"{field} must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise DecisionV2ExperimentError(f"{field} must be finite and positive")
    return parsed


def _output_path(raw: Mapping[str, object], field: str) -> Path:
    value = Path(_required_text(raw, field))
    return value.resolve() if value.is_absolute() else (REPOSITORY_ROOT / value).resolve()


def _exact_candidate_ids(raw: Mapping[str, object]) -> tuple[str, str]:
    value = raw.get("candidate_ids")
    if not isinstance(value, list) or tuple(value) != _CANDIDATE_IDS:
        raise DecisionV2ExperimentError("candidate_ids must be exactly [det_ir, det_sar]")
    return _CANDIDATE_IDS


def load_decision_v2_config(path: str | Path) -> DecisionV2Config:
    """Load the candidate-only config and reject every unsupported setting."""
    source_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DecisionV2ExperimentError(f"cannot read decision v2 config: {source_path}") from exc
    if not isinstance(raw, dict):
        raise DecisionV2ExperimentError("decision v2 config must be a mapping")
    expected_fields = {
        "model_id",
        "model_version",
        "seed",
        "output_root",
        "training_split",
        "validation_split",
        "candidate_ids",
        "feature_dim",
        "hidden_size",
        "epochs",
        "batch_size",
        "learning_rate",
        "device",
    }
    if set(raw) != expected_fields:
        raise DecisionV2ExperimentError("decision v2 config has unexpected or missing fields")

    model_id = _required_text(raw, "model_id")
    if model_id != _CANDIDATE_MODEL_ID:
        raise DecisionV2ExperimentError(f"model_id must be {_CANDIDATE_MODEL_ID}")
    training_split = _required_text(raw, "training_split")
    validation_split = _required_text(raw, "validation_split")
    if training_split != Split.TRAIN.value:
        raise DecisionV2ExperimentError("training_split must be train")
    if validation_split != Split.VAL.value:
        raise DecisionV2ExperimentError("validation_split must be val")
    feature_dim = _positive_int(raw, "feature_dim")
    if feature_dim != DECISION_FEATURE_DIM:
        raise DecisionV2ExperimentError(f"feature_dim must be {DECISION_FEATURE_DIM}")
    device = _required_text(raw, "device")
    if device != "cpu":
        raise DecisionV2ExperimentError("device must be cpu for reproducible candidate training")

    return DecisionV2Config(
        source_path=source_path,
        model_id=model_id,
        model_version=_required_text(raw, "model_version"),
        seed=_positive_int(raw, "seed", zero_allowed=True),
        output_root=_output_path(raw, "output_root"),
        training_split=training_split,
        validation_split=validation_split,
        candidate_ids=_exact_candidate_ids(raw),
        feature_dim=feature_dim,
        hidden_size=_positive_int(raw, "hidden_size"),
        epochs=_positive_int(raw, "epochs"),
        batch_size=_positive_int(raw, "batch_size"),
        learning_rate=_positive_float(raw, "learning_rate"),
        device=device,
    )


def choose_reward_target(utilities: Mapping[str, float]) -> int:
    """Choose the reward target; ties intentionally remain with the IR candidate."""
    if set(utilities) != set(_CANDIDATE_IDS) or not all(
        isinstance(key, str) for key in utilities
    ):
        raise DecisionV2ExperimentError("utilities must contain exactly det_ir and det_sar")
    values: list[float] = []
    for candidate_id in _CANDIDATE_IDS:
        value = utilities[candidate_id]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DecisionV2ExperimentError("utilities must be finite scores in [0, 1]")
        parsed = float(value)
        if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
            raise DecisionV2ExperimentError("utilities must be finite scores in [0, 1]")
        values.append(parsed)
    return 1 if values[1] > values[0] else 0


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _load_evidence(path: str | Path) -> tuple[DecisionRewardRecord, ...]:
    evidence_path = Path(path).resolve()
    if not evidence_path.is_file():
        raise DecisionV2ExperimentError(f"missing evidence: {evidence_path}")
    try:
        records = read_decision_reward_records(evidence_path)
    except (OSError, UnicodeError, DecisionRewardArtifactError) as exc:
        raise DecisionV2ExperimentError(f"invalid evidence: {exc}") from exc
    if not records:
        raise DecisionV2ExperimentError("invalid evidence: reward evidence is empty")
    return records


def _partition_records(
    records: Sequence[DecisionRewardRecord], config: DecisionV2Config
) -> tuple[tuple[DecisionRewardRecord, ...], tuple[DecisionRewardRecord, ...]]:
    train_records: list[DecisionRewardRecord] = []
    val_records: list[DecisionRewardRecord] = []
    for record in records:
        if record.split is Split.TEST:
            raise DecisionV2ExperimentError("test evidence must never be consumed")
        if record.split is Split.TRAIN:
            if record.source != "cross_fitted" or record.fold_id is None:
                raise DecisionV2ExperimentError("train evidence must be cross_fitted")
            train_records.append(record)
        elif record.split is Split.VAL:
            if record.source != "held_out_validation" or record.fold_id is not None:
                raise DecisionV2ExperimentError("val evidence must be held_out_validation")
            val_records.append(record)
        else:
            raise DecisionV2ExperimentError("test evidence must never be consumed")
    if not train_records:
        raise DecisionV2ExperimentError("reward evidence has no cross_fitted train records")
    if not val_records:
        raise DecisionV2ExperimentError("reward evidence has no held_out_validation val records")
    return tuple(train_records), tuple(val_records)


class SceneQualityFeatureProvider:
    """Build public decision features from the frozen scene model and image statistics."""

    def __init__(
        self,
        *,
        scene_manifest_path: str | Path = _DEFAULT_SCENE_MANIFEST,
        scene_model_path: str | Path = _DEFAULT_SCENE_WEIGHT,
        device: str = "cpu",
    ) -> None:
        self.scene_manifest_path = Path(scene_manifest_path).resolve()
        self.scene_model_path = Path(scene_model_path).resolve()
        if device != "cpu":
            raise DecisionV2ExperimentError("decision v2 feature provider requires cpu")
        self._rows = self._read_rows()
        if not self.scene_model_path.is_file():
            raise DecisionV2ExperimentError(f"missing scene model for feature provider: {self.scene_model_path}")
        self._analyzer = PixelSceneAnalyzer(self.scene_model_path, device=device)
        self._quality = BasicQualityEstimator()

    def _read_rows(self) -> dict[str, dict[str, str]]:
        if not self.scene_manifest_path.is_file():
            raise DecisionV2ExperimentError(
                f"missing scene manifest for feature provider: {self.scene_manifest_path}"
            )
        try:
            with self.scene_manifest_path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                required = {"image_path", "split", "sensor_type", "process_version"}
                if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                    raise DecisionV2ExperimentError("scene manifest has missing required fields")
                rows: dict[str, dict[str, str]] = {}
                for row in reader:
                    image_path = row.get("image_path", "")
                    frame_id = Path(image_path).stem
                    if not frame_id or frame_id in rows:
                        raise DecisionV2ExperimentError("scene manifest has duplicate or invalid frame_id")
                    rows[frame_id] = row
        except (OSError, UnicodeError, csv.Error) as exc:
            raise DecisionV2ExperimentError("cannot read scene manifest") from exc
        return rows

    def __call__(self, record: DecisionRewardRecord) -> torch.Tensor:
        row = self._rows.get(record.frame_id)
        if row is None or row.get("split") != record.split.value:
            raise DecisionV2ExperimentError(f"scene manifest does not match evidence frame: {record.frame_id}")
        image_path = (self.scene_manifest_path.parent / row["image_path"]).resolve()
        try:
            with Image.open(image_path) as image:
                pixels = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise DecisionV2ExperimentError(f"cannot read feature image: {image_path}") from exc
        trace_id = f"decision_v2_{record.frame_id}"
        item = ImageInput(
            meta=FrameMeta(
                frame_id=record.frame_id,
                image_path=image_path,
                label_path=None,
                sensor_type=SensorType(row["sensor_type"]),
                scene_label=SceneLabel.UNKNOWN,
                split=record.split,
                width=int(pixels.shape[1]),
                height=int(pixels.shape[0]),
                sha256=None,
                process_version=row["process_version"],
            ),
            image=pixels,
        )
        return build_decision_features(
            self._analyzer.analyze(item, trace_id), self._quality.assess(item, trace_id)
        )


def default_feature_provider(config: DecisionV2Config) -> FeatureProvider:
    """Build the real provider lazily so tests and candidate checks need no weights."""
    del config
    return SceneQualityFeatureProvider()


def _dataset_from_records(
    records: Sequence[DecisionRewardRecord], feature_provider: FeatureProvider, feature_dim: int
) -> TensorDataset:
    features: list[torch.Tensor] = []
    targets: list[int] = []
    for record in records:
        feature = feature_provider(record)
        if not isinstance(feature, torch.Tensor) or feature.ndim != 1 or feature.numel() != feature_dim:
            raise DecisionV2ExperimentError("feature provider must return a one-dimensional feature tensor")
        feature = feature.detach().to(dtype=torch.float32, device="cpu")
        if not torch.isfinite(feature).all():
            raise DecisionV2ExperimentError("feature provider returned non-finite values")
        features.append(feature)
        targets.append(choose_reward_target(record.candidate_utilities))
    return TensorDataset(torch.stack(features), torch.tensor(targets, dtype=torch.long))


def _validate_output(config: DecisionV2Config, overwrite_artifacts: bool) -> None:
    if config.output_root.exists():
        if not config.output_root.is_dir():
            raise DecisionV2ExperimentError("candidate output_root must be a directory")
        if any(config.output_root.iterdir()) and not overwrite_artifacts:
            raise DecisionV2ExperimentError(
                f"candidate artifacts already exist: {config.output_root}; pass --overwrite-artifacts"
            )


def train_decision_v2(
    config: DecisionV2Config,
    evidence_path: str | Path,
    *,
    feature_provider: FeatureProvider | None = None,
    overwrite_artifacts: bool = False,
) -> dict[str, object]:
    """Train a candidate route policy from train OOF evidence and evaluate it on val only."""
    evidence_path = Path(evidence_path).resolve()
    records = _load_evidence(evidence_path)
    train_records, val_records = _partition_records(records, config)
    _validate_output(config, overwrite_artifacts)
    provider = feature_provider if feature_provider is not None else default_feature_provider(config)
    _set_seed(config.seed)
    train_dataset = _dataset_from_records(train_records, provider, config.feature_dim)
    val_dataset = _dataset_from_records(val_records, provider, config.feature_dim)
    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    model = DecisionPolicyNetwork(config.hidden_size).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    for _ in range(config.epochs):
        model.train()
        for features, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()

    model.eval()
    route_counts = {candidate_id: 0 for candidate_id in config.candidate_ids}
    selected_utilities: list[float] = []
    with torch.inference_mode():
        for index, record in enumerate(val_records):
            logits = model(val_dataset.tensors[0][index].unsqueeze(0))
            route = int(logits.argmax(dim=1).item())
            candidate_id = config.candidate_ids[route]
            route_counts[candidate_id] += 1
            selected_utilities.append(float(record.candidate_utilities[candidate_id]))
    validation_mean_utility = sum(selected_utilities) / len(selected_utilities)
    if not math.isfinite(validation_mean_utility):
        raise DecisionV2ExperimentError("validation mean utility must be finite")

    config.output_root.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), config.weight_path)
    report: dict[str, object] = {
        "status": "candidate_not_promoted",
        "model_id": config.model_id,
        "model_version": config.model_version,
        "candidate_ids": list(config.candidate_ids),
        "seed": config.seed,
        "evidence_sha256": _sha256(evidence_path),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "validation_mean_utility": validation_mean_utility,
        "validation_route_counts": route_counts,
        "weight_sha256": _sha256(config.weight_path),
    }
    config.report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
