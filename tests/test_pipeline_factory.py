import pytest

from common.errors import ConfigError
from decision.quality_baseline import BasicQualityEstimator
from decision.rule_based import RuleBasedPlanner
from detection.baseline import BaselineDetector
from incremental.buffer import IncrementalBuffer
from pipeline.factory import PipelineComponents, build_pipeline
from pipeline.preprocessing import IdentityPreprocessor
from pipeline.v1_controller import V1Pipeline
from scene_understanding.baseline import BaselineSceneAnalyzer


def _components(**overrides):
    values = {
        "preprocessor": IdentityPreprocessor(),
        "scene_analyzer": BaselineSceneAnalyzer(),
        "quality_estimator": BasicQualityEstimator(),
        "decision_engine": RuleBasedPlanner(),
        "detectors": {
            "baseline": BaselineDetector(4, detector_id="baseline"),
            "det_ir": BaselineDetector(4, detector_id="det_ir"),
            "det_sar": BaselineDetector(4, detector_id="det_sar"),
        },
        "incremental_selector": IncrementalBuffer(),
        "default_detector_id": "baseline",
        "backend": "cpu",
    }
    values.update(overrides)
    return PipelineComponents(**values)


def test_build_pipeline_accepts_contract_implementations():
    pipeline = build_pipeline(_components())

    assert isinstance(pipeline, V1Pipeline)
    assert pipeline.default_detector_id == "baseline"


def test_components_reject_detector_registry_key_mismatch():
    with pytest.raises(ConfigError, match="registry key"):
        _components(detectors={"det_ir": BaselineDetector(4, detector_id="wrong")})


def test_components_require_registered_default_detector():
    with pytest.raises(ConfigError, match="default_detector_id"):
        _components(default_detector_id="missing")
