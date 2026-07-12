# Scene Agent 配套质量评估与任务决策

## 负责人

同学 3；该目录是场景认知岗位的配套决策代码，不是独立第七岗位。

## 模块职责

评估 blur、contrast、noise、brightness 等非监督质量属性，并基于场景与质量给出检测器、预处理、输入尺寸和阈值等场景指令。该模块只请求策略，不运行检测器或 NMS；输出由同学 1 Pipeline 传给同学 4 Detector Agent。

## 代码放置位置

`decision/`；其上游 `scene_understanding/`，下游是同学 1 的 Pipeline 与同学 4 的 DetectorRouter。

## 当前状态

`baseline`：规则策略存在；QualityEstimator 的 v1 接入和训练/策略消融尚待实现。

### 当前代码与实际作用

- `quality_baseline.py` 中的 `BasicQualityEstimator` 生成非监督的图像质量统计，并返回 v1 `QualityResult`。
- `rule_based.py` 中的 `RuleBasedPlanner` 接收 v1 `SceneResult` 和 `QualityResult`，生成 v1 `StrategyResult`。
- 请求/实际检测器与 Router fallback 由 V1 Pipeline 记录；这些规则均不是正式 Decision Model。

当前结论：质量统计和规则决策已接入 V1 Pipeline，正式学习式质量/决策模型尚未实现。

正式实现分别实现 `common.interfaces.QualityEstimator` 与 `DecisionEngine`，输出 `QualityResult` 和 `StrategyResult`。DecisionEngine 只选择稳定的 `detector_id`，不加载检测权重；注册与资源规则见 [正式模型接入指南](../docs/model_integration_guide.md)。

### 负责人接下来要完成的事项

- 实现 v1 `QualityEstimator.assess(ImageInput, trace_id)`，质量分数只表示图像属性，不作为天气监督标签。
- 实现 v1 `DecisionEngine.plan(SceneResult, QualityResult)` 并输出 `StrategyResult`。
- 只请求 `detector_id` 和检测参数，不在决策模块中加载检测器或执行 NMS。
- 完成固定策略与决策策略的同数据、同权重消融实验，并记录 fallback 规则。

## 输入类型（v1）

`QualityEstimator` 接收 `ImageInput`、`trace_id`；`DecisionEngine` 接收 `SceneResult`、`QualityResult`。

## 输出类型（v1）

`QualityResult` 与 `StrategyResult`。

## 必须实现的 Protocol

```python
class QualityEstimator(Protocol):
    def assess(self, item: ImageInput, trace_id: str) -> QualityResult: ...

class DecisionEngine(Protocol):
    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult: ...
```

## 最小实现模板

```python
from common.contracts_v1 import QualityResult, QualityLevel

class MyQualityEstimator:
    def assess(self, item, trace_id):
        return QualityResult(item.meta.frame_id, trace_id, 0.0, 0.0, 0.0, 0.0,
                             QualityLevel.UNKNOWN, "quality_stub_v1")
```

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","blur_score":0.0,"contrast_score":0.0,"noise_score":0.0,"brightness_score":0.0,"quality_level":"unknown","model_version":"quality_stub_v1","warnings":[]}
```

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","detector_id":"det_ir","preprocess_ops":["raw"],"input_size":[640,512],"conf_threshold":0.25,"nms_threshold":0.45,"fusion_mode":"none","fallback_used":false,"strategy_version":"decision_stub_v1","warnings":[]}
```

## 如何单独运行

当前尚无正式 CLI，负责人完成模块后必须补充。

## 测试

当前规则 baseline 由 `tests/test_demo_pipeline.py` 覆盖；正式实现必须新增 Quality/Decision Protocol、阈值范围、未知输入 fallback 与策略消融测试。

## 禁止事项

- 不让 `Detector` 接收完整 `StrategyResult`；Pipeline 只提取 `DetectionRequest`。
- 不实现模型路由、NMS、YOLO 推理或检测 mAP。
- 不重新定义公共 v1 类型，且不把质量属性当成真实天气监督标签。
- 不修改数据、split、classes 或提交权重。

## PR 验收标准

- 两个 Protocol 的签名精确匹配 `common/interfaces.py`；
- `StrategyResult.detector_id` 是请求值，降级事实由 Pipeline/Router 记录；
- 所有阈值有限且在 `[0, 1]`，warning 为唯一 snake_case code；
- 测试、复现配置和本 README 同步更新。
