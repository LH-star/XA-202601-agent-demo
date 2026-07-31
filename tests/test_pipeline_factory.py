import pytest

from common.errors import ConfigError
from decision.quality_baseline import BasicQualityEstimator
from decision.rule_based import RuleBasedPlanner
from detection.baseline import BaselineDetector
from incremental.buffer import IncrementalBuffer
from pipeline.factory import (
    PipelineComponents,
    build_pipeline,
    validate_functional_model_assembly,
)
from pipeline.preprocessing import IdentityPreprocessor
from pipeline.v1_controller import V1Pipeline
from scene_understanding.baseline import BaselineSceneAnalyzer


class SceneModelDouble:
    def analyze(self, item, trace_id):
        raise NotImplementedError


class DecisionModelDouble:
    def plan(self, scene, quality):
        raise NotImplementedError


class DetectorModelDouble:
    def __init__(self, detector_id):
        self.detector_id = detector_id

    def detect(self, item, request):
        raise NotImplementedError


class MultiRoleModelDouble(SceneModelDouble, DecisionModelDouble, DetectorModelDouble):
    pass


class NonCallableSceneModelDouble:
    analyze = 1


class NonCallableDecisionModelDouble:
    plan = 1


class NonCallableDetectorModelDouble:
    detector_id = "det_ir"
    detect = 1


class EmptyIdDetectorModelDouble:
    detector_id = " "

    def detect(self, item, request):
        raise NotImplementedError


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


def test_three_functional_model_gate_accepts_independent_test_doubles():
    validate_functional_model_assembly(
        scene_analyzer=SceneModelDouble(),
        decision_engine=DecisionModelDouble(),
        detectors={"det_ir": DetectorModelDouble("det_ir")},
    )


@pytest.mark.parametrize(
    ("scene_analyzer", "decision_engine", "detectors", "message"),
    [
        pytest.param(object(), DecisionModelDouble(), {"det_ir": DetectorModelDouble("det_ir")}, "scene_understanding", id="scene"),
        pytest.param(SceneModelDouble(), object(), {"det_ir": DetectorModelDouble("det_ir")}, "task_decision", id="decision"),
        pytest.param(SceneModelDouble(), DecisionModelDouble(), {}, "target_detection", id="detector"),
    ],
)
def test_three_functional_model_gate_rejects_a_missing_role(
    scene_analyzer,
    decision_engine,
    detectors,
    message,
):
    with pytest.raises(ConfigError, match=message):
        validate_functional_model_assembly(
            scene_analyzer=scene_analyzer,
            decision_engine=decision_engine,
            detectors=detectors,
        )


@pytest.mark.parametrize(
    ("scene_analyzer", "decision_engine", "detectors", "message"),
    [
        pytest.param(
            NonCallableSceneModelDouble(),
            DecisionModelDouble(),
            {"det_ir": DetectorModelDouble("det_ir")},
            "scene_understanding",
            id="scene-analyze-not-callable",
        ),
        pytest.param(
            SceneModelDouble(),
            NonCallableDecisionModelDouble(),
            {"det_ir": DetectorModelDouble("det_ir")},
            "task_decision",
            id="decision-plan-not-callable",
        ),
        pytest.param(
            SceneModelDouble(),
            DecisionModelDouble(),
            {"det_ir": NonCallableDetectorModelDouble()},
            "target_detection",
            id="detector-detect-not-callable",
        ),
        pytest.param(
            SceneModelDouble(),
            DecisionModelDouble(),
            {"det_ir": EmptyIdDetectorModelDouble()},
            "target_detection",
            id="detector-id-empty",
        ),
    ],
)
def test_three_functional_model_gate_rejects_non_callable_role_methods(
    scene_analyzer,
    decision_engine,
    detectors,
    message,
):
    with pytest.raises(ConfigError, match=message):
        validate_functional_model_assembly(
            scene_analyzer=scene_analyzer,
            decision_engine=decision_engine,
            detectors=detectors,
        )


def test_ir_and_sar_detectors_do_not_replace_the_decision_model():
    detectors = {
        "det_ir": DetectorModelDouble("det_ir"),
        "det_sar": DetectorModelDouble("det_sar"),
    }

    with pytest.raises(ConfigError, match="task_decision"):
        validate_functional_model_assembly(
            scene_analyzer=SceneModelDouble(),
            decision_engine=object(),
            detectors=detectors,
        )


def test_functional_roles_require_different_object_instances():
    shared = MultiRoleModelDouble("det_ir")

    with pytest.raises(ConfigError, match="different object instances"):
        validate_functional_model_assembly(
            scene_analyzer=shared,
            decision_engine=shared,
            detectors={"det_ir": shared},
        )
