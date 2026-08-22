"""Frozen configuration boundary for the learned detector-request policy."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

import yaml

from decision.model import DECISION_CLASSES, DECISION_FEATURE_DIM


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_FORMAL_MODEL_ID = "decision_v1"
_FORMAL_VERSION = "1.0.0"
_FORMAL_SEED = 20260705
_FORMAL_MANIFEST = REPOSITORY_ROOT / "docs" / "scene_manifest.csv"
_FORMAL_SCENE_WEIGHT = REPOSITORY_ROOT / "artifacts" / "models" / "scene" / "scene_v1" / "model.pth"
_FORMAL_OUTPUT_ROOT = REPOSITORY_ROOT / "artifacts" / "models" / "decision" / _FORMAL_MODEL_ID


class DecisionExperimentError(ValueError):
    """Raised when a decision-training configuration drifts from the formal contract."""


@dataclass(frozen=True, slots=True)
class DecisionExperimentConfig:
    source_path: Path
    model_id: str
    model_version: str
    seed: int
    scene_manifest_path: Path
    scene_model_path: Path
    output_root: Path
    training_splits: tuple[str, str]
    detector_classes: tuple[str, str]
    feature_dim: int
    hidden_size: int
    epochs: int
    batch_size: int
    learning_rate: float
    device: str
    onnx_opset: int

    @property
    def weight_path(self) -> Path:
        return self.output_root / "model.pth"

    @property
    def metrics_path(self) -> Path:
        return self.output_root / "metrics_val.json"

    @property
    def onnx_path(self) -> Path:
        return self.output_root / f"{self.model_id}.onnx"

    @property
    def model_spec_path(self) -> Path:
        return self.output_root / "model_spec.yaml"

    @property
    def reference_input_path(self) -> Path:
        return self.output_root / "reference_input.npy"

    @property
    def reference_output_path(self) -> Path:
        return self.output_root / "reference_output.npy"


def _required_text(raw: Mapping[str, object], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise DecisionExperimentError(f"{field} must be a non-empty string")
    return value.strip()


def _positive_int(raw: Mapping[str, object], field: str, *, zero_allowed: bool = False) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise DecisionExperimentError(f"{field} must be an integer")
    if value < 0 or (value == 0 and not zero_allowed):
        raise DecisionExperimentError(f"{field} must be positive")
    return value


def _positive_float(raw: Mapping[str, object], field: str) -> float:
    value = raw.get(field)
    if isinstance(value, bool):
        raise DecisionExperimentError(f"{field} must be finite and positive")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise DecisionExperimentError(f"{field} must be finite and positive") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise DecisionExperimentError(f"{field} must be finite and positive")
    return parsed


def _repository_path(raw: Mapping[str, object], field: str) -> Path:
    value = Path(_required_text(raw, field))
    return (REPOSITORY_ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _two_strings(raw: Mapping[str, object], field: str) -> tuple[str, str]:
    value = raw.get(field)
    if not isinstance(value, list) or len(value) != 2 or not all(
        isinstance(entry, str) and entry for entry in value
    ):
        raise DecisionExperimentError(f"{field} must be a two-item string list")
    return value[0], value[1]


def load_decision_config(path: str | Path) -> DecisionExperimentConfig:
    """Load the immutable `decision_v1` configuration."""
    source_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DecisionExperimentError(f"cannot read decision config: {source_path}") from exc
    if not isinstance(raw, dict):
        raise DecisionExperimentError("decision config must be a mapping")
    onnx = raw.get("onnx")
    if not isinstance(onnx, dict):
        raise DecisionExperimentError("onnx must be a mapping")

    model_id = _required_text(raw, "model_id")
    model_version = _required_text(raw, "model_version")
    seed = _positive_int(raw, "seed", zero_allowed=True)
    manifest_path = _repository_path(raw, "scene_manifest_path")
    scene_model_path = _repository_path(raw, "scene_model_path")
    output_root = _repository_path(raw, "output_root")
    training_splits = _two_strings(raw, "training_splits")
    detector_classes = _two_strings(raw, "detector_classes")
    feature_dim = _positive_int(raw, "feature_dim")
    onnx_opset = _positive_int(onnx, "opset")

    if model_id != _FORMAL_MODEL_ID:
        raise DecisionExperimentError(f"model_id must be {_FORMAL_MODEL_ID}")
    if model_version != _FORMAL_VERSION:
        raise DecisionExperimentError(f"model_version must be {_FORMAL_VERSION}")
    if seed != _FORMAL_SEED:
        raise DecisionExperimentError(f"seed must be {_FORMAL_SEED}")
    if manifest_path != _FORMAL_MANIFEST:
        raise DecisionExperimentError("scene_manifest_path must use canonical docs/scene_manifest.csv")
    if scene_model_path != _FORMAL_SCENE_WEIGHT:
        raise DecisionExperimentError("scene_model_path must use the formal scene_v1 weight")
    if output_root != _FORMAL_OUTPUT_ROOT:
        raise DecisionExperimentError("output_root must use the canonical decision_v1 artifact directory")
    if training_splits != ("train", "val"):
        raise DecisionExperimentError("training_splits must be exactly train and val")
    if detector_classes != DECISION_CLASSES:
        raise DecisionExperimentError(f"detector_classes must be {list(DECISION_CLASSES)}")
    if feature_dim != DECISION_FEATURE_DIM:
        raise DecisionExperimentError(f"feature_dim must be {DECISION_FEATURE_DIM}")
    if onnx_opset != 17:
        raise DecisionExperimentError("onnx opset must be 17")

    return DecisionExperimentConfig(
        source_path=source_path,
        model_id=model_id,
        model_version=model_version,
        seed=seed,
        scene_manifest_path=manifest_path,
        scene_model_path=scene_model_path,
        output_root=output_root,
        training_splits=training_splits,
        detector_classes=detector_classes,
        feature_dim=feature_dim,
        hidden_size=_positive_int(raw, "hidden_size"),
        epochs=_positive_int(raw, "epochs"),
        batch_size=_positive_int(raw, "batch_size"),
        learning_rate=_positive_float(raw, "learning_rate"),
        device=_required_text(raw, "device"),
        onnx_opset=onnx_opset,
    )
