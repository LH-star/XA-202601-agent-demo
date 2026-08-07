from incremental.buffer import CandidateRecord, IncrementalBuffer
from incremental.data_config import build_proxy_data_yaml
from incremental.distillation import (
    IncrementalTrainingWrapper,
    KDLoss,
    LwFLoss,
    clone_model_for_teacher,
    extend_yolo_head,
    freeze_model,
)
from incremental.evaluator import IncrementalEvaluatorImpl, build_evaluation_result
from incremental.manifest import (
    IncrementalSample,
    load_incremental_manifest,
    validate_split_stage_pair,
    validate_stage,
)

__all__ = [
    # buffer
    "CandidateRecord",
    "IncrementalBuffer",
    # data_config
    "build_proxy_data_yaml",
    # distillation
    "IncrementalTrainingWrapper",
    "KDLoss",
    "LwFLoss",
    "clone_model_for_teacher",
    "extend_yolo_head",
    "freeze_model",
    # evaluator
    "IncrementalEvaluatorImpl",
    "build_evaluation_result",
    # manifest
    "IncrementalSample",
    "load_incremental_manifest",
    "validate_split_stage_pair",
    "validate_stage",
]
