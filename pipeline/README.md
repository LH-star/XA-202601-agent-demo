# 项目总控与系统集成 Pipeline

## 负责人

同学 1，项目总负责人 / 系统架构设计师；负责架构、进度、接口、材料和答辩统筹，不替代其他岗位实现模型算法。

## 模块职责

统一项目需求、模块边界和输入输出格式，将数据输入、场景认知、质量/决策、检测、在线增量选择和计时编排成单帧结果；负责 `trace_id`、warning、fallback 与最终 `PipelineResult`。同时维护进度和交付清单，汇总设计报告、演示流程和答辩材料。Pipeline 只编排，不实现各岗位的模型训练细节。

## 代码放置位置

`pipeline/`；公共类型和 Protocol 在 `common/`，演示入口在 `tools/run_demo.py`。

## 当前状态

`partial`：存在基于 `common/contracts.py` 的旧 MVP demo。Contracts v1 已定义，但 Pipeline、Router、baseline 与 demo 的一次性迁移属于 PR2，尚未实现。

### 当前代码与实际作用

- `controller.py` 中的 `AgentPipeline` 完成旧 MVP 串联：读取单图、场景 baseline、规则决策、基准/YOLO 检测、置信度过滤、候选缓冲和旧 `PipelineResult`。
- `tools/run_demo.py` 是当前公共演示入口，可输出 JSON 和检测可视化；不传权重时使用亮度基准检测器，传权重时使用 YOLO adapter。
- 当前运行链仍依赖旧 `common/contracts.py`。`common/contracts_v1.py`、`common/interfaces.py`、JSON Schema 和安全序列化已经定义并有测试，但尚未接入该运行链。
- 当前缺少实际 Preprocessor、QualityEstimator、DetectorRouter、v1 DetectionRequest、结构化 Router fallback 和 DeploymentTimingResult。

当前结论：旧 MVP 可以用于演示和回归测试；正式 Contracts v1 Pipeline 尚未完成，不能把旧 demo 当成最终架构。

### 负责人接下来要完成的事项

- 以 PR2 为一次性迁移单位，将 Pipeline、baseline、YOLO adapter、buffer 和 demo 全部迁移到 Contracts v1。
- 构造 `DetectionRequest` 后再调用 Detector；Router 只接收 `detector_id`，不能重新解析整个 StrategyResult。
- 在最终 `PipelineResult` 中记录 requested/resolved detector、fallback 状态与原因。
- 保证预处理前后 FrameMeta 身份不变，resize 后检测框恢复到原图坐标。
- 在线只调用 `IncrementalSelector`，离线 `IncrementalEvaluator` 不进入单帧 Pipeline。
- PR2 完成并通过端到端测试后，再清理旧 `common/contracts.py` 的 legacy dataclass。
- 建立阶段性成果收集表，要求同学 2-6 提交代码版本、配置、指标、图表、模型摘要和可复现命令，供最终报告与答辩统一使用。

## 输入类型（v1）

`ImageInput`，以及来自 `Preprocessor`、`SceneAnalyzer`、`QualityEstimator`、`DecisionEngine`、`DetectorRouter`、`Detector` 和 `IncrementalSelector` 的 v1 输出。

## 输出类型（v1）

`PipelineResult`，必须包含 requested/resolved detector、fallback 状态与原因、detection、incremental selection 和 timing。

## 必须实现的 Protocol

Pipeline 本身不新增算法 Protocol；它只能调用下列已冻结 Protocol：

```python
class Preprocessor(Protocol):
    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput: ...

class DetectorRouter(Protocol):
    def resolve(self, detector_id: str) -> Detector: ...
```

其余精确签名见 `common/interfaces.py` 和 [Contracts v1](../docs/module_contracts.md)。在线 Pipeline 不调用离线 `IncrementalEvaluator`。

## 最小实现模板

```python
def run_one(item, trace_id, scene_analyzer):
    scene = scene_analyzer.analyze(item, trace_id)
    return scene  # PR2 将在此处组装完整 PipelineResult。
```

```json
{"contract_version":"1.0","trace_id":"trace_001","frame_id":"ir_air_000001","requested_detector_id":"det_ir","resolved_detector_id":"det_ir","fallback_used":false,"fallback_reason":null,"warnings":[]}
```

## 如何单独运行

```powershell
# 运行当前旧 MVP demo；此命令不表示 Contracts v1 Pipeline 已迁移。
python -m tools.run_demo --image "<IR 或 SAR 图像路径>" --classes "<classes.txt 路径>" --output artifacts\demo_result.png
```

## 测试

```powershell
python -m pytest -q tests/test_demo_pipeline.py tests/test_demo_cli.py tests/test_contracts_v1.py tests/test_interfaces.py
```

PR2 必须增加 v1 PipelineResult、Router fallback、身份保持、原图坐标和在线/离线分离的端到端测试。

## 禁止事项

- 在 PR2 前不要半迁移旧 pipeline，也不要在模块间维护 legacy/v1 双映射。
- 不重复定义公共 dataclass，不让 Router 重新解释完整 StrategyResult。
- 不直接实现检测、场景、增量、数据处理或设备后端算法。
- 不吞掉可恢复错误；fallback 必须在最终 PipelineResult 中可追踪。

## PR 验收标准

- PR2 以一次性迁移为单位，所有在线结果使用同一 `frame_id`、`trace_id`；
- `requested_detector_id`、`resolved_detector_id`、`fallback_used`、`fallback_reason` 满足 v1 校验；
- Detector 只收到 `DetectionRequest`，预处理不改变 FrameMeta 身份；
- 端到端测试、CLI 说明、计时口径和 README 与真实实现一致。
