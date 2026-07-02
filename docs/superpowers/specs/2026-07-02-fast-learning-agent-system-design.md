# 用于时变场景的快速学习智能体系统设计

## 1. 目标与边界

构建模块化单体系统，将图像读取、场景/传感器认知、任务决策、目标检测、后处理、增量样本注入、模型更新、版本管理和端到端计时连接为可运行闭环。

第一周采用“契约优先、轻量基线、后端可替换”的 MVP。场景认知、任务决策、目标检测均执行真实轻量逻辑。训练模型以后通过适配器替换，主控制器不变。

当前没有昇腾 310B 环境。第一阶段仅验收静态输入、标准算子、ONNX 导出检查、OM 转换脚本模板、ACL 接口和 CPU 模拟后端。获得设备并完成 OM/ACL 实测前，不得宣称 310B 部署成功或报告设备端 FPS。

比赛数据仅限本地使用，不上传或进入公开仓库。IR、SAR 默认按独立样本处理；文件名相似不证明空间配准，缺少元数据和抽样验证时禁止像素级融合。

## 2. 已核验数据基线

- 750 张 PNG、750 个标签、2956 个框，尺寸均为 640×512。
- IR 540 张，SAR 210 张。
- air 175、sea 169、urban 203、forest 203。
- `classes.txt`：`soldier`、`small_aircraft`、`warship`、`tank`。
- 各类框数：611、701、701、943。
- 无缺失/孤立标签、非法类别、越界归一化坐标或完全重复图像。
- SAR 无 air 场景；划分与报告必须记录该覆盖缺口。

## 3. 当前缺失模块

1. 工程配置、依赖、随机种子和配置快照。
2. 数据审计、防泄漏划分、清单和哈希。
3. 场景/传感器认知模型。
4. 任务决策模型及安全默认策略。
5. 检测器接口、基线后端和后处理。
6. 增量缓冲、模型更新、New-mAP/KRR。
7. 模型注册、候选隔离、发布和回滚。
8. 端到端控制器、结构化日志和 FPS 统计。
9. ONNX、OM、ACL 部署适配层。
10. 自动化测试和交付文档。

## 4. 推荐目录

```text
plan/
├── datasets/{manifests,splits}/
├── configs/{experiments,deployment}/
├── models/{registry.py,versions/}
├── scene_understanding/{interface.py,baseline.py}
├── decision/{interface.py,rule_based.py}
├── detection/{interface.py,baseline.py,postprocess.py,backends/}
├── incremental/{buffer.py,learner.py,evaluator.py,versioning.py}
├── deployment/{export_onnx.py,convert_om.sh,acl_backend.py,benchmark.py}
├── pipeline/{controller.py,fallbacks.py,telemetry.py}
├── common/{contracts.py,errors.py,config.py,reproducibility.py}
├── tools/{audit_dataset.py,create_splits.py,run_pipeline.py}
├── tests/
├── docs/
├── artifacts/
├── pyproject.toml
└── README.md
```

`artifacts/`、模型权重、原始数据、运行日志和敏感实验输出不得进入公开仓库。

## 5. 架构与主流程

系统在单一 Python 进程内通过强类型契约协作。训练框架、ONNX Runtime 和 ACL 位于后端适配器之后。

```text
图像读取与校验 → 场景/传感器认知 → 任务策略 → 策略化预处理
→ 目标检测 → 坐标恢复/后处理 → 结果/日志/端到端计时
→ 增量样本缓冲 → 模型更新/评估 → 发布或拒绝
```

至少三个功能模型为场景认知、任务决策、目标检测；增量学习构成第四项模型能力。

## 6. 公共数据契约

```python
@dataclass(frozen=True)
class ImageInput:
    image_id: str
    image: np.ndarray
    source_path: Path
    sensor_hint: str | None = None
    timestamp: float | None = None

@dataclass(frozen=True)
class SceneResult:
    scene_type: str
    sensor_type: str
    infrared_quality: float
    sar_quality: float
    noise_level: float
    interference_level: float
    confidence: float
    warnings: tuple[str, ...] = ()

@dataclass(frozen=True)
class StrategyResult:
    preprocessing_mode: str
    detector_name: str
    input_size: tuple[int, int]
    confidence_threshold: float
    nms_threshold: float
    sensor_weight: float
    fallback_used: bool = False

@dataclass(frozen=True)
class DetectionResult:
    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    inference_time: float
    model_version: str
    warnings: tuple[str, ...] = ()

@dataclass(frozen=True)
class PipelineResult:
    image_id: str
    scene: SceneResult
    strategy: StrategyResult
    detections: DetectionResult
    total_time: float
    end_to_end_fps: float
    trace_id: str
```

约束：`boxes` 为原图坐标系 `[N,4] xyxy`；`scores`、`labels` 为 `[N]`；类别运行时读取 `classes.txt`；质量、置信度、权重位于 `[0,1]`；未知传感器返回 `unknown`；`input_size` 统一为 `(width,height)`；时间单位为秒。

## 7. 模块协议

```python
class SceneAnalyzer(Protocol):
    def analyze(self, item: ImageInput) -> SceneResult: ...

class StrategyPlanner(Protocol):
    def plan(self, scene: SceneResult) -> StrategyResult: ...

class Detector(Protocol):
    def detect(self, item: ImageInput, strategy: StrategyResult) -> DetectionResult: ...

class IncrementalLearner(Protocol):
    def update(self, batch: IncrementalBatch) -> ModelCandidate: ...

class ModelRegistry(Protocol):
    def evaluate_and_promote(
        self, candidate: ModelCandidate, metrics: IncrementalMetrics
    ) -> PromotionResult: ...
```

成员 1 维护公共契约和配置 Schema。接口变更须先修改契约测试，再由直接上下游共同评审。

## 8. 主控制器伪代码

```python
def run(image_path: Path) -> PipelineResult:
    trace_id, started = new_trace_id(), monotonic()
    item = image_loader.load(image_path)

    try:
        scene = scene_analyzer.analyze(item)
        validate_scene_result(scene)
    except RecoverableModelError as exc:
        scene = fallbacks.default_scene(item, reason=str(exc))
        telemetry.fallback(trace_id, "scene", exc)

    try:
        strategy = strategy_planner.plan(scene)
        validate_strategy_result(strategy)
    except RecoverableModelError as exc:
        strategy = fallbacks.safe_strategy(scene, reason=str(exc))
        telemetry.fallback(trace_id, "decision", exc)

    try:
        prepared = preprocessor.apply(item, strategy.preprocessing_mode,
                                      strategy.input_size)
    except PreprocessingError as exc:
        prepared = preprocessor.safe_resize(item, strategy.input_size)
        telemetry.fallback(trace_id, "preprocessing", exc)

    try:
        raw = detectors.get(strategy.detector_name).detect(prepared, strategy)
    except RecoverableModelError as exc:
        raw = detectors.get("baseline").detect(
            prepared, fallbacks.detector_strategy(strategy))
        telemetry.fallback(trace_id, "detection", exc)

    detections = postprocessor.restore_original_coordinates(
        raw, item.image.shape[:2], strategy.confidence_threshold,
        strategy.nms_threshold)
    elapsed = monotonic() - started
    result = PipelineResult(item.image_id, scene, strategy, detections,
                            elapsed, 1.0 / max(elapsed, 1e-9), trace_id)
    telemetry.success(result)
    incremental_buffer.consider(item, result)
    return result
```

FPS 从图像读取前计时至结构化结果形成。批量基准同时报告预热次数、批大小、样本数、P50/P95 延迟和持续吞吐。

## 9. 异常回退

- 输入损坏或非法：拒绝样本。
- 场景失败：返回 `unknown` 和保守质量值。
- 决策失败：使用固定输入尺寸、默认阈值和基线检测器。
- 预处理失败：安全缩放，不执行复杂增强。
- 主检测器失败：调用基线；基线也失败则返回带警告的空安全结果。
- 类别变化、标签越界或数据交叉：立即终止训练/发布。
- New-mAP、KRR、回归或导出不达标：隔离候选，活动版本不变。
- 配置或注册表损坏：停止服务，禁止静默降级。

## 10. 增量学习与版本

冻结注入批次后先检查数据泄漏，再从当前活动模型训练候选，分别评估新类和旧类，计算 New-mAP 与 `KRR = mAPold_after / mAPold_before`，最后执行回归与导出检查。分母为零时标记不可比较并拒绝自动发布。第一周仅验证机制，不虚构成绩。

```text
models/versions/detector/detector-1.2.0/
├── metadata.json
├── config.snapshot.yaml
├── classes.txt
├── split_hashes.json
├── metrics.json
├── model.onnx
├── model.om
└── checksums.sha256
```

`model.om` 仅在真实设备环境转换后生成。实验保存 Git 提交号、种子、依赖、模型签名、数据/划分哈希、指标、延迟、回退记录和部署环境。

## 11. 六人任务依赖

| 成员 | 主责 | 第一周交付 | 前置依赖 |
|---|---|---|---|
| 1 | 架构、契约、Pipeline、合并 | 接口、控制器、日志、测试入口 | 无 |
| 2 | 数据、划分、场景认知 | 防泄漏划分、场景基线 | 1 |
| 3 | 任务决策 | 规则模型、默认回退 | 1、2 |
| 4 | 目标检测 | 适配器、基线、后处理 | 1、3 |
| 5 | 增量学习 | 缓冲、指标、发布门禁 | 1、4 |
| 6 | 部署与性能 | ONNX检查、ACL模拟、计时 | 1、4 |

成员 5 的候选模型交成员 6 做导出检查；取得 310B 后，成员 4、5、6 联合做精度对齐和设备性能验证。

## 12. 第一周 MVP

1. 第 1 天：工程、配置、契约、随机种子、测试框架。
2. 第 2 天：数据审计、类别校验、分层划分、哈希。
3. 第 3 天：场景基线和决策模型。
4. 第 4 天：检测基线、后处理、端到端控制器。
5. 第 5 天：增量缓冲、New-mAP/KRR、注册表。
6. 第 6 天：ONNX 检查、ACL 模拟、链路计时。
7. 第 7 天：联合测试并冻结 `mvp-0.1.0`。

验收：一条命令输出完整 `PipelineResult` JSON；三个功能模型真实执行；回退返回带警告安全结果；固定种子划分可复现且无交叉；类别严格读取文件；增量指标和门禁可运行；输出阶段耗时和端到端 FPS；ONNX/ACL 接口可执行但不声称已完成 310B 实测；核心行为有自动测试。

## 13. 后续路线

- 第 2 周：训练轻量检测器、交叉验证、过拟合监控。
- 第 3 周：训练场景模型，替换规则依赖。
- 第 4 周：首批类别增量、回放缓冲、蒸馏。
- 第 5 周：多批次增量与 New-mAP/KRR 消融。
- 第 6 周：压缩、静态 ONNX、标准算子审查。
- 第 7 周：取得 310B 后转换 OM、ACL 推理、精度对齐。
- 第 8 周：端到端 FPS、故障演练、版本回滚。
- 第 9 周：实验报告、手册、部署脚本、演示。
- 第 10 周：冻结提交版本、全量复现、交付审计。

## 14. 测试与合并

- 测试驱动开发：每项行为先写失败测试，再实现最小代码。
- 合并前运行单元、契约和最小端到端测试。
- 每个变更只负责一个模块，由直接下游评审。
- 公共契约变更同步更新所有消费者及测试。
- 所有精度、FPS、导出或部署完成声明须附当次验证证据。

