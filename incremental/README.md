# 增量学习模块

在线实现 `common.interfaces.IncrementalSelector` 并返回 `IncrementalSelectionResult`；离线模型比较实现 `IncrementalEvaluator` 并返回 `IncrementalEvaluationResult`。两者不得退回单一 `bool consider()`；资源与接入示例见 [正式模型接入指南](../docs/model_integration_guide.md)。

## 负责人

同学 5，增量学习负责人；New-mAP 与 KRR 对应赛事 20 分增量指标。

## 模块职责

在线选择不确定或有价值的候选样本，离线完成少样本增量训练、旧类知识保持、新类表现评估与候选模型晋级。按低复杂度顺序实现 Replay、Replay+KD，旧类保持不足时再评估 EWC；不承担同学 4 的基础检测器训练。

## 代码放置位置

`incremental/`；数据来自 `docs/incremental_split_manifest.csv`，基础检测模型和评估协议与同学 4 对齐。

任务领取、接口交付和验收命令统一见 [同学 5：增量学习交付卡](../docs/issue_backlog.md#同学-5增量学习交付卡)。任务状态只在 backlog 更新，本 README 只说明模块边界和使用方式。

## 当前状态

`reference`：在线 `IncrementalBuffer.select()` 已实现 v1 `IncrementalSelector` 并返回结构化结果；正式选样策略、离线 `IncrementalEvaluator`、Replay/KD/EWC 均未完成。

### 当前代码与实际作用

- `buffer.py` 中的 `IncrementalBuffer` 在检测为空或最高置信度低于阈值时，保存 `frame_id` 和图像路径元数据。
- 它不复制受限图像、不确认标签、不训练模型，返回结构化 v1 `IncrementalSelectionResult`。
- 当前没有 Replay、KD、KRR、New-mAP、候选模型评估或稳定版本晋级实现。

当前结论：该模块是 V1 在线候选元数据选择器，不等于增量学习系统。

## MVP/reference 边界

- `IncrementalBuffer` 是在线 reference Selector，只保存候选元数据，不复制图像、不确认标签、不训练模型。
- 它当前被 reference Pipeline 使用，但不代表 Replay、KD、EWC、New-mAP 或 KRR 已实现。
- 离线 `IncrementalEvaluator` 不进入逐帧在线 Pipeline。
- 后续正式 Selector 可以替换选样规则，离线训练和模型晋级仍保持独立。

**退役条件：**正式 Selector 完成选样协议、候选可追溯测试并通过 `PipelineComponents.incremental_selector` 接入后，可以停止默认使用该 buffer。若它仍作为简单选样基线，应保留用于消融；只有默认装配、测试和实验均不再引用时才可删除。Evaluator、Replay 和 KD 的完成不自动意味着在线 Selector 必须删除。

### 负责人接下来要完成的事项

- 保持在线选样符合 v1 `IncrementalSelector`，并继续返回结构化 `IncrementalSelectionResult`。
- 将离线评估实现为 `IncrementalEvaluator`，返回 `IncrementalEvaluationResult`；在线 Pipeline 不调用 Evaluator。
- 先实现 Replay，再实现 Replay+KD；只有旧类保持不足时再评估 EWC。
- 统一记录 base/candidate 版本、old mAP、KRR、New-mAP、更新时间和晋级/拒绝原因。
- 未经人工确认的新样本不得进入训练，未达门槛的候选模型不得覆盖稳定模型。
- 向同学 1 提交每轮 New-mAP、KRR、更新时间、对比图和创新方案说明，用于报告与答辩。

## 输入类型（v1）

在线选择接收 `ImageInput`、`DetectionResult`；离线评估接收 `base_model_version`、`candidate_model_version`、`stage`。

## 输出类型（v1）

在线输出 `IncrementalSelectionResult`；离线输出 `IncrementalEvaluationResult`。两者不能混用。

## 必须实现的 Protocol

```python
class IncrementalSelector(Protocol):
    def select(self, item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult: ...

class IncrementalEvaluator(Protocol):
    def evaluate(self, base_model_version: str, candidate_model_version: str,
                 stage: str) -> IncrementalEvaluationResult: ...
```

## 最小实现模板

```python
from common.contracts import IncrementalSelectionResult

class NeverSelect:
    def select(self, item, detections):
        return IncrementalSelectionResult(item.meta.frame_id, detections.trace_id,
                                          False, "not_selected", 0.0, "selector_stub_v1")
```

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","selected":false,"reason":"not_selected","uncertainty_score":0.0,"selector_version":"selector_stub_v1","warnings":[]}
```

## 如何单独运行

当前尚无正式 CLI，负责人完成模块后必须补充。

## 测试

当前 buffer 由 `tests/test_demo_pipeline.py` 覆盖；正式实现必须新增 Selector、Evaluator、晋级/拒绝、KRR/New-mAP 和离线不进入 Pipeline 的测试。

## 禁止事项

- 不修改原始数据、标签、split 或随意创建新类别。
- 在线 Pipeline 不得调用 `IncrementalEvaluator` 或触发训练。
- 不用 `bool` 替代结构化评估结果，不覆盖稳定模型而跳过指标门槛。
- 不提交 replay 数据、权重、缓存或训练产物。

## PR 验收标准

- 在线/离线 Protocol、类型和测试严格分离；
- 每次评估记录 base/candidate 版本、方法、old mAP、KRR、New-mAP、耗时与晋级原因；
- `promoted=false` 时稳定模型版本不变；
- README、配置、可复现命令与指标摘要齐全。
