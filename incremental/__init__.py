"""Incremental exports with training dependencies loaded only on demand."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "CandidateRecord": ("incremental.buffer", "CandidateRecord"),
    "IncrementalBuffer": ("incremental.buffer", "IncrementalBuffer"),
    "FORBIDDEN_TRAINING_STAGES": ("incremental.data_config", "FORBIDDEN_TRAINING_STAGES"),
    "build_proxy_data_yaml": ("incremental.data_config", "build_proxy_data_yaml"),
    "IncrementalTrainingWrapper": ("incremental.distillation", "IncrementalTrainingWrapper"),
    "KDLoss": ("incremental.distillation", "KDLoss"),
    "LwFLoss": ("incremental.distillation", "LwFLoss"),
    "clone_model_for_teacher": ("incremental.distillation", "clone_model_for_teacher"),
    "extend_yolo_head": ("incremental.distillation", "extend_yolo_head"),
    "freeze_model": ("incremental.distillation", "freeze_model"),
    "IncrementalEvaluatorImpl": ("incremental.evaluator", "IncrementalEvaluatorImpl"),
    "IncrementalMetrics": ("incremental.evaluator", "IncrementalMetrics"),
    "build_evaluation_result": ("incremental.evaluator", "build_evaluation_result"),
    "IncrementalSample": ("incremental.manifest", "IncrementalSample"),
    "load_incremental_manifest": ("incremental.manifest", "load_incremental_manifest"),
    "validate_split_stage_pair": ("incremental.manifest", "validate_split_stage_pair"),
    "validate_stage": ("incremental.manifest", "validate_stage"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Avoid importing Torch-based distillation code during online inference."""

    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
