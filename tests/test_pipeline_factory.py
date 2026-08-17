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
    def __init__(self, detector_id="det_ir"):
        SceneModelDouble.__init__(self)
        DecisionModelDouble.__init__(self)
        DetectorModelDouble.__init__(self, detector_id)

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
    shared = MultiRoleModelDouble()

    with pytest.raises(ConfigError, match="different object instances"):
        validate_functional_model_assembly(
            scene_analyzer=shared,
            decision_engine=shared,
            detectors={"det_ir": shared},
        )


def test_pixel_scene_analyzer_injection(tmp_path):
    """验证 PixelSceneAnalyzer 能通过 PipelineComponents 正确注入并运行（使用临时模型）"""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18
    from scene_understanding.adapter import PixelSceneAnalyzer
    from pipeline.factory import PipelineComponents, build_pipeline
    from pipeline.preprocessing import IdentityPreprocessor
    from decision.quality_baseline import BasicQualityEstimator
    from decision.rule_based import RuleBasedPlanner
    from detection.baseline import BaselineDetector
    from incremental.buffer import IncrementalBuffer
    import numpy as np
    from pathlib import Path
    from common.contracts import ImageInput, FrameMeta, SensorType, SceneLabel, Split

    # 1. 创建临时模型权重
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 4)

    model_path = tmp_path / "model.pth"
    torch.save(model.state_dict(), model_path)

    # 2. 用临时权重实例化 adapter
    analyzer = PixelSceneAnalyzer(str(model_path))

    detectors = {
        "baseline": BaselineDetector(class_count=4, detector_id="baseline"),
    }

    components = PipelineComponents(
        preprocessor=IdentityPreprocessor(),
        scene_analyzer=analyzer,
        quality_estimator=BasicQualityEstimator(),
        decision_engine=RuleBasedPlanner(),
        detectors=detectors,
        incremental_selector=IncrementalBuffer(),
        default_detector_id="baseline",
    )

    pipeline = build_pipeline(components)

    img_array = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    meta = FrameMeta(
        frame_id="test_injection",
        image_path=Path("/fake/random_name.png"),
        label_path=None,
        sensor_type=SensorType.UNKNOWN,
        scene_label=SceneLabel.UNKNOWN,
        split=Split.TEST,
        width=100,
        height=100,
        sha256=None,
        process_version="raw",
    )
    item = ImageInput(meta=meta, image=img_array)

    result = pipeline.run(item, trace_id="injection_test")

    assert result.scene.scene_label in (SceneLabel.AIR, SceneLabel.SEA, SceneLabel.URBAN, SceneLabel.FOREST)
    assert 0.0 <= result.scene.scene_confidence <= 1.0
    print(f"注入测试通过！预测场景: {result.scene.scene_label}, 置信度: {result.scene.scene_confidence:.4f}")


def test_pixel_scene_analyzer_preserves_the_registered_model_identity(tmp_path):
    import numpy as np
    import torch

    from common.contracts import FrameMeta, ImageInput, SceneLabel, SensorType, Split
    from scene_understanding.adapter import PixelSceneAnalyzer
    from scene_understanding.model import build_scene_model

    model_path = tmp_path / "scene.pth"
    torch.save(build_scene_model().state_dict(), model_path)
    analyzer = PixelSceneAnalyzer(model_path, model_version="scene_v1@1.0.0")
    item = ImageInput(
        meta=FrameMeta(
            frame_id="scene_identity",
            image_path=tmp_path / "image.png",
            label_path=None,
            sensor_type=SensorType.IR,
            scene_label=SceneLabel.UNKNOWN,
            split=Split.TEST,
            width=32,
            height=32,
            sha256=None,
            process_version="raw",
        ),
        image=np.zeros((32, 32), dtype=np.uint8),
    )

    result = analyzer.analyze(item, trace_id="scene-identity")

    assert result.model_version == "scene_v1@1.0.0"
