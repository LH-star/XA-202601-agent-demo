"""Stable public import surface for Contracts v1.

Business modules import shared result types from this module. Versioned
definitions remain in ``common.contracts_v1`` for schema and compatibility work.
"""

from common.contracts_v1 import (
    CONTRACT_VERSION,
    DeploymentBenchmarkResult,
    DeploymentTimingResult,
    DetectionRequest,
    DetectionResult,
    FrameMeta,
    ImageInput,
    IncrementalEvaluationResult,
    IncrementalSelectionResult,
    PipelineResult,
    QualityLevel,
    QualityResult,
    SceneDescriptionResult,
    SceneLabel,
    SceneResult,
    SensorResolutionResult,
    SensorType,
    Split,
    StrategyResult,
    calculate_krr,
)

__all__ = [
    "CONTRACT_VERSION",
    "DeploymentBenchmarkResult",
    "DeploymentTimingResult",
    "DetectionRequest",
    "DetectionResult",
    "FrameMeta",
    "ImageInput",
    "IncrementalEvaluationResult",
    "IncrementalSelectionResult",
    "PipelineResult",
    "QualityLevel",
    "QualityResult",
    "SceneDescriptionResult",
    "SceneLabel",
    "SceneResult",
    "SensorResolutionResult",
    "SensorType",
    "Split",
    "StrategyResult",
    "calculate_krr",
]
