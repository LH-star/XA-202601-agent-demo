# XA-202601 六人模块边界与接口契约

本文档定义项目模块的职责、非职责、调用关系和跨模块数据格式。模块内部可替换，公共契约字段、单位和错误语义不得自行修改。

## 1. Contracts v1 状态

Contracts v1 的实施分三步：

1. PR1 新增 `common/contracts_v1.py`、`common/interfaces.py`、序列化规则、11 个 JSON Schema 和契约测试。
2. PR2 已将 Pipeline、baseline、YOLO adapter、候选选择和 Demo 迁移到 v1；`common/contracts.py` 已删除 legacy dataclass 并稳定重新导出 Contracts v1。
3. PR3 规划包括正式模型注册、CPU/设备 backend、CI 和自动门禁。当前模型注册、Scene/Decision/Detector 的 CPU ONNX backend、基础四模型的真实 Ascend310B4 OM/ACL backend，以及增量候选已完成真实 Ascend310B4 OM/ACL 技术验收；GitHub Actions 与官方最终评分尚未实现，不得把这些规划写成完成状态。

业务代码在 PR2 之后只能使用：

```python
from common.contracts import PipelineResult
```

`common/contracts_v1.py` 保留为版本定义文件；业务模块不长期直接导入它。

## Contracts v1 公共导入规则

- `common/contracts.py` 是所有业务模块的稳定公共类型入口；`common/contracts_v1.py` 是版本定义、Schema 和契约测试入口。
- Pipeline、baseline、YOLO adapter、候选选择与 demo 已迁移到 v1。禁止恢复 legacy dataclass、复制同名类型或维护 legacy/v1 的双重字段映射。
- 业务模块统一使用稳定公共入口：

  ```python
  from common.contracts import DetectionResult
  ```

- `common/contracts.py` 负责稳定再导出，`common/contracts_v1.py` 继续只承担版本定义；业务代码不长期依赖版本定义文件。

## 2. 通用约定

- JSON 字段使用 `snake_case`，所有序列化契约包含 `contract_version: "1.0"`。
- `sensor_type` 只允许 `IR`、`SAR`、`UNKNOWN`。
- `scene_label` 只允许 `air`、`sea`、`urban`、`forest`、`unknown`。
- `split` 只服务数据来源追踪，不能用于在线模型路由。
- 在线单帧结果必须拥有相同的 `frame_id` 和 `trace_id`；manifest 不保存运行级 trace。
- 图像尺寸写作 `[width, height]`；检测框为原图像素 `xyxy_pixels`。
- 跨模块耗时统一为毫秒，并使用 `_ms` 后缀。
- 所有浮点数必须有限；JSON 输出使用 `json.dumps(..., allow_nan=False)`。
- warnings 是有序、唯一、非空的小写 snake_case code 数组，例如 `unknown_scene`。
- ImageInput 仅是 Python 内存对象，图像 ndarray 不进入任何 JSON。
- 类别名称只从 `classes.txt` 或数据集配置读取。

## 3. Contracts v1

### 3.1 FrameMeta 与 ImageInput

`FrameMeta` 表示可追溯样本：

```text
contract_version, frame_id, image_path, label_path, sensor_type,
scene_label, split, width, height, sha256, process_version
```

`ImageInput` 仅包含：

```text
meta: FrameMeta
image: numpy.ndarray
```

Preprocessor 只能改变图像数组；不得改变 FrameMeta。resize 后坐标仍必须恢复到 FrameMeta 描述的原图像素空间。

### 3.2 在线结果

以下结果都包含 `contract_version`、`frame_id` 和 `trace_id`：

| 类型 | 核心字段 | 说明 |
| --- | --- | --- |
| `SceneResult` | `scene_label`、`sensor_type`、`scene_confidence`、`model_version` | 场景与传感器结果。 |
| `SensorResolutionResult` | `sensor_type`、`sensor_confidence`、`model_version` | 仅匿名输入的像素模态判别；结果只能是 `IR` 或 `SAR`。 |
| `QualityResult` | blur/contrast/noise/brightness scores、`quality_level` | 图像属性，不是天气或遮挡监督标签。 |
| `StrategyResult` | `detector_id`、`preprocess_ops`、阈值、`input_size` | 决策请求。`fallback_used` 仅表示决策回退。 |
| `DetectionRequest` | `input_size`、`conf_threshold`、`nms_threshold` | Detector 仅消费该精简请求。 |
| `DetectionResult` | boxes、scores、labels、`inference_time_ms` | boxes 为原图 `xyxy_pixels`。 |
| `IncrementalSelectionResult` | `selected`、`reason`、`uncertainty_score` | 在线候选选择，不训练模型。 |
| `DeploymentTimingResult` | `stage_times_ms`、`total_time_ms` | 单帧在线耗时。 |

`DetectionRequest` 不携带 `detector_id`、`preprocess_ops` 或 `fusion_mode`：前者由 Router 消费，后两者由 Pipeline 前置步骤消费。

```json
{
  "contract_version": "1.0",
  "frame_id": "ir_r1_base_air_000010",
  "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c",
  "input_size": [640, 512],
  "conf_threshold": 0.25,
  "nms_threshold": 0.45
}
```

### 3.3 离线结果

`IncrementalEvaluationResult` 用于离线模型评估与晋级：

```text
contract_version, evaluation_id, stage, base_model_version,
candidate_model_version, method, old_map_before, old_map_after, krr,
new_map, update_time_ms, promoted, rejection_reason, warnings
```

它不包含 `frame_id` 或 `trace_id`，也不进入实时 PipelineResult。

`calculate_krr(old_map_before, old_map_after)` 是统一的比赛 mAP50 计算入口。
`KRR = old_map_after / old_map_before`，所以 KRR 可以大于 1；
`old_map_before == 0` 时必须抛出 `ContractError`，不得生成 NaN 或 Infinity。
`IncrementalEvaluationResult` 还会校验已填入的 KRR 与这两个 mAP50 字段一致。

`SceneDescriptionResult` 是由 `SceneResult` 和 `QualityResult` 派生的独立审计结果，记录
结构化场景、质量分数、来源模型版本、固定 `weather=unknown` 和确定性描述文本。它不进入
现有 `PipelineResult`，不读取文件名、目录或标签 metadata，也不增加双图配对或同步融合契约。

`DeploymentBenchmarkResult` 用于多轮性能测试：

```text
contract_version, benchmark_id, backend, model_versions, warmup_runs,
measured_runs, avg_latency_ms, p95_latency_ms, end_to_end_fps, warnings
```

它与 `DeploymentTimingResult` 分离，禁止将 benchmark 字段塞入单帧结果。

### 3.4 路由与最终 PipelineResult

DecisionEngine 请求 `strategy.detector_id`；DetectorRouter 只接收该 ID 并返回带稳定 `detector_id` 属性的 Detector。Router 不重新解释完整 StrategyResult。

PipelineResult 除 scene、quality、strategy、detections、incremental_selection 和 timing 外，必须记录：

```text
requested_detector_id
resolved_detector_id
fallback_used
fallback_reason
```

约束：

- `requested_detector_id == strategy.detector_id`；
- 不降级时 requested 与 resolved 相同，`fallback_used=false`，`fallback_reason=null`；
- Router 降级时 `fallback_used=true`，`fallback_reason` 必须是非空 snake_case code；
- 顶层 fallback 只描述路由降级，不替代 StrategyResult 的决策回退标记；
- 所有在线子结果的 frame_id 和 trace_id 必须与 PipelineResult 相同。

```json
{
  "contract_version": "1.0",
  "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c",
  "frame_id": "ir_r1_base_air_000010",
  "scene": {"contract_version": "1.0", "frame_id": "ir_r1_base_air_000010", "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c", "scene_label": "air", "sensor_type": "IR", "scene_confidence": 0.93, "model_version": "scene-v1", "warnings": []},
  "quality": {"contract_version": "1.0", "frame_id": "ir_r1_base_air_000010", "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c", "blur_score": 0.1, "contrast_score": 0.8, "noise_score": 0.2, "brightness_score": 0.7, "quality_level": "high", "model_version": "quality-v1", "warnings": []},
  "strategy": {"contract_version": "1.0", "frame_id": "ir_r1_base_air_000010", "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c", "detector_id": "det_ir", "preprocess_ops": ["raw"], "input_size": [640, 512], "conf_threshold": 0.25, "nms_threshold": 0.45, "fusion_mode": "none", "fallback_used": false, "strategy_version": "decision-v1", "warnings": []},
  "requested_detector_id": "det_ir",
  "resolved_detector_id": "det_ir",
  "fallback_used": false,
  "fallback_reason": null,
  "detections": {"contract_version": "1.0", "frame_id": "ir_r1_base_air_000010", "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c", "boxes": [], "scores": [], "labels": [], "coordinate_format": "xyxy_pixels", "model_version": "det-ir-v1", "inference_time_ms": 18.7, "warnings": []},
  "incremental_selection": {"contract_version": "1.0", "frame_id": "ir_r1_base_air_000010", "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c", "selected": false, "reason": "not_selected", "uncertainty_score": 0.1, "selector_version": "selector-v1", "warnings": []},
  "timing": {"contract_version": "1.0", "frame_id": "ir_r1_base_air_000010", "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c", "backend": "cpu", "model_versions": ["scene-v1", "det-ir-v1"], "stage_times_ms": {"scene": 7.4, "detection": 18.7}, "total_time_ms": 28.0, "warnings": []},
  "warnings": []
}
```

### 3.5 Protocol 边界

公共 Python Protocol 为：

```text
Preprocessor.process(ImageInput, ops) -> ImageInput
SensorResolver.resolve(ImageInput, trace_id) -> SensorResolutionResult
SceneAnalyzer.analyze(ImageInput, trace_id) -> SceneResult
QualityEstimator.assess(ImageInput, trace_id) -> QualityResult
DecisionEngine.plan(SceneResult, QualityResult) -> StrategyResult
DetectorRouter.resolve(detector_id) -> Detector
Detector.detect(ImageInput, DetectionRequest) -> DetectionResult
IncrementalSelector.select(ImageInput, DetectionResult) -> IncrementalSelectionResult
IncrementalEvaluator.evaluate(base_model_version, candidate_model_version, stage) -> IncrementalEvaluationResult
```

在线顺序固定为：

```text
ImageInput -> SceneAnalyzer -> QualityEstimator -> DecisionEngine
-> Preprocessor -> DetectorRouter -> DetectionRequest -> Detector
-> IncrementalSelector -> DeploymentTimingResult -> PipelineResult
```

## 4. 文档职责与契约真源

本项目不把全部说明堆进一份 README。成员先从根 README 入门，再按任务进入详细契约和模块文档：

| 位置 | 唯一职责 |
| --- | --- |
| `README.md` | 第一次上手、模块速查、公共命令和 Git/PR 流程 |
| `docs/module_contracts.md` | 跨模块调用、输入输出、错误、资源交付和验收契约 |
| `docs/model_integration_guide.md` | 正式模型代码、权重、注册表和 `PipelineComponents` 装配 |
| `docs/issue_backlog.md` | 唯一任务状态、依赖和领取入口 |
| 各模块 `README.md` | 模块内部文件、专项命令、reference 边界和退役条件 |
| `common/contracts_v1.py` | Python 数据 Contract 的版本定义真源 |
| `common/interfaces.py` | 可替换业务行为的 Python Protocol 真源 |
| `schemas/*.schema.json` | 跨进程或落盘 JSON 的机器校验真源 |

Markdown 用于解释如何使用，不得重新创造字段；业务代码统一从 `common.contracts` 导入稳定类型。Contract 字段变更先修改版本定义、Schema 和契约测试，再同步本文档与调用方。

## 5. 同学 1：系统架构与集成

**代码目录**：`common/`、`pipeline/`、公共配置、根文档和集成测试。

### 模块定位

同学 1 维护跨模块边界和在线编排，把各岗位提交的实现装配成可追踪的 `PipelineResult`，但不代替其他岗位训练模型。

### 负责

- 维护公共 Contract、Protocol、Schema、错误、序列化和版本规则；
- 维护 `PipelineComponents`、Router、单帧 Pipeline、trace、计时和 fallback；
- 审核模型注册记录，并把正式实现接入独立装配入口；
- 维护契约测试、集成测试和发布验收入口。

### 不负责

- 不训练场景、检测或增量学习模型；
- 不修改数据标签、classes 和 canonical split；
- 不伪造设备 backend、板端延迟或比赛指标。

### 调用关系

CLI 或上层应用创建 `ImageInput` 并调用 Pipeline。显式 `IR`/`SAR` 输入依次调用 SceneAnalyzer、QualityEstimator、DecisionEngine、Preprocessor、DetectorRouter、Detector 和 IncrementalSelector；匿名 `UNKNOWN/AUTO` 输入先调用 SensorResolver，再以其像素判别的模态进入相同链路。`SensorResolutionResult` 写入 `PipelineResult`，并记录模型版本、计时和告警。DecisionEngine 先根据场景与质量生成有序 `preprocess_ops`，Preprocessor 再执行这些候选操作。正式组件由各岗位实现并通过 `PipelineComponents` 注入。

### Protocol / 方法签名

```python
build_pipeline(components: PipelineComponents) -> V1Pipeline
V1Pipeline.run(item: ImageInput, trace_id: str | None = None) -> PipelineResult
SensorResolver.resolve(item: ImageInput, trace_id: str) -> SensorResolutionResult
DetectorRouter.resolve(detector_id: str) -> Detector
validate_functional_model_assembly(scene_analyzer, decision_engine, detectors) -> None
build_scene_description(scene: SceneResult, quality: QualityResult) -> SceneDescriptionResult
```

Router 只消费 `detector_id`，不得重新解释完整 `StrategyResult`。Detector 只消费 `ImageInput` 和 `DetectionRequest`。

### 输入

- 一帧带 `FrameMeta` 的 `ImageInput`；
- 已实现公共 Protocol 的组件对象；
- 与注册表一致的 detector ID、backend 和模型版本。

### 输出

- `PipelineResult`，包含 scene、quality、strategy、detections、incremental selection 和 timing；
- `requested_detector_id`、`resolved_detector_id`、`fallback_used`、`fallback_reason`；
- 独立 `SceneDescriptionResult`，由结构化 scene/quality 生成且不改变 `PipelineResult`；
- 可由 `common.serialization.dumps_json()` 安全输出的标准 JSON。

### 最小调用示例

```python
from pipeline.factory import build_pipeline

pipeline = build_pipeline(components)
result = pipeline.run(item)
```

`components` 必须由已登记组件构造；完整装配示例见 [正式模型接入指南](model_integration_guide.md)。

### 资源交付

- 公共 Contract/Protocol 与 Schema 变更记录；
- `configs/model_registry.yaml` 的已审核条目；
- Pipeline 配置、集成测试、最终 JSON 样例和运行命令；
- 不提交其他岗位的大权重或私有 tensor 输出。

### 错误与 fallback

- 输入缺失或坏图抛出 `InputError`，不进入模型链路；
- Router 解析失败时由 Pipeline 明确请求默认 Detector 并记录 requested/resolved；
- 可恢复 backend 错误只能触发有记录的 fallback，不能静默替换；
- 非有限浮点在 Contract 或 `allow_nan=False` 序列化阶段被拒绝。
- `calculate_krr()` 对 `old_map_before == 0` 显式失败；三功能装配缺少任一角色时由 `validate_functional_model_assembly()` 抛出 `ConfigError`。

### 当前状态与正式替换

Contracts v1、Router、factory、模型注册基础和 reference Pipeline 已完成。Issue #34 的 KRR 契约、`SceneDescriptionResult` 和 `validate_functional_model_assembly()` 契约门禁已完成。三种功能固定为场景理解、任务决策和目标检测，IR/SAR 两个 Detector 只算目标检测一种功能，不能替代任务决策。`pipeline.formal.build_formal_pipeline()` 已验证 registry SHA256 并装配本地 `scene_v1`、`decision_v1`、`det_ir_v1`、`det_sar_v1`，且通过真实 IR/SAR 单帧 smoke；它不修改 `pipeline/v1_controller.py` 的公共编排语义。基础四模型、`sensor_v1` 与增量候选已通过真实 Ascend310B4 OM/ACL Pipeline 技术验收，默认 Demo、质量和增量 selector 仍包含 reference/proxy；GitHub Actions 与官方最终评分尚未实现。

### 验收命令

```powershell
python -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py tests/test_serialization_v1.py tests/test_pipeline_factory.py tests/test_scene_description.py tests/test_pipeline_v1.py
python -m tools.run_pipeline_v1 --image "D:\path\to\one_image.png"
```

## 6. 同学 2：数据审计与数据工程

**代码目录**：`data_pipeline/`、数据类 `tools/`、数据资源文档和数据工程测试。

### 模块定位

同学 2 维护全项目的数据真源和可复现划分，把受限原始数据转换为各岗位可读取、可追踪且不泄漏的本地数据资产。

### 负责

- 原始数据只读审计、标注校验、SHA256 和尺寸统计；
- 维护冻结的 `base_split_v1`、YOLO 标准目录和相对路径 manifest；
- IR/SAR 独立候选处理、公共 Dataset、场景和增量清单；
- 校验每位成员使用同一原始样本和同一 train/val/test 分配。

### 不负责

- 不训练或选择最终模型；
- 不假设 IR/SAR 空间配准；
- 不做无证据同步增强或虚构监督标签；
- 不修改原始数据。

### 调用关系

受限原始数据是上游；同学 3 读取 `scene_manifest.csv`，同学 4 读取本机 `dataset.yaml`，同学 5 读取 `incremental_split_manifest.csv`。在线需要预处理时，Pipeline 通过 `Preprocessor` 调用符合身份约束的实现。

### Protocol / 方法签名

```python
Preprocessor.process(item: ImageInput, ops: tuple[str, ...]) -> ImageInput
MultiModalManifestDataset(manifest_path, mode, transform=None)
```

`MultiModalManifestDataset` 不是在线 Protocol，而是离线公共读取层；`mode` 支持 `detection` 和 `classification`。

### 输入

- 受限原始 IR/SAR 图像、YOLO 标签和 `classes.txt`；
- `configs/data_split_v1.yaml` 与 `docs/base_split_manifest.csv`；
- 可选、独立的 IR/SAR 图像处理模式。

### 输出

- `artifacts/data_manifest.csv` 和审计报告；
- 本机 `artifacts/yolo_dataset/`、`dataset.yaml`、split manifest；
- `docs/scene_manifest.csv`、`docs/incremental_split_manifest.csv`；
- Dataset 样本字典、图像数组和检测/分类目标。

### 最小调用示例

```python
from data_pipeline.dataset import MultiModalManifestDataset

dataset = MultiModalManifestDataset(
    "docs/scene_manifest.csv",
    mode="classification",
)
sample = dataset[0]
```

普通成员初始化固定数据：

```powershell
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
```

### 资源交付

- canonical manifest、数据配置、classes、字段说明和 SHA256；
- 处理版本、增强参数、excluded 样本与标签哈希检查；
- 本机生成大数据集不提交 Git，仓库只提交可移植配置和清单。

### 错误与 fallback

- 坏图、缺标签、哈希变化、样本缺失或额外样本立即失败；
- 普通成员不得通过修改 seed 绕过 canonical split；
- 未确认 IR/SAR 配对时不做同步增强；
- Preprocessor 不得改变 frame_id、来源路径、split 或 sensor_type，resize 后检测框必须恢复到原图坐标。

### 当前状态与正式替换

数据审计、750 样本 canonical split、相对路径 manifest、bootstrap、YOLO 导出和公共 Dataset 属于正式基础。raw 是默认基准；denoise 是候选；CLAHE 和 sharpen 只保留实验记录。后续增强版本不得覆盖 raw，也不得改变标签。

### 验收命令

```powershell
python -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_bootstrap.py tests/test_data_engineering_manifests.py
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
```

## 7. 同学 3：场景认知、质量评估与任务决策

**代码目录**：`scene_understanding/`、`decision/`、对应测试和实验报告。

### 模块定位

同学 3 负责把单帧图像转换为场景、质量和检测策略，不直接执行检测。场景和质量结果是决策输入，策略只请求 detector ID、预处理操作和检测参数。

### 负责

- 识别 `air/sea/urban/forest`、估计 IR/SAR 和图像质量；
- 输出 SceneResult、QualityResult、StrategyResult；
- 选择 detector_id、阈值、输入尺寸与有序 preprocess_ops；
- 比较固定策略和决策策略。

### 不负责

- 不训练检测器；
- 不修改检测后处理；
- 不创建无标注依据的天气类别；
- 不实现增量训练或部署 backend。

### 调用关系

在线 Pipeline 调用 SceneAnalyzer 和 QualityEstimator，再把两者结果交给 DecisionEngine。DecisionEngine 输出的 `detector_id` 由 Pipeline 传给 Router；同学 3 不直接导入或实例化同学 4 的具体 Detector。

### Protocol / 方法签名

```python
SceneAnalyzer.analyze(item: ImageInput, trace_id: str) -> SceneResult
QualityEstimator.assess(item: ImageInput, trace_id: str) -> QualityResult
DecisionEngine.plan(scene: SceneResult, quality: QualityResult) -> StrategyResult
```

### 输入

- `ImageInput` 及其不可变身份信息；
- SceneAnalyzer 与 QualityEstimator 使用相同 `trace_id`；
- DecisionEngine 只消费 `SceneResult` 和 `QualityResult`。

### 输出

- `SceneResult`：scene、sensor、confidence、model version；
- `QualityResult`：blur/contrast/noise/brightness 与 quality level；
- `StrategyResult`：detector ID、有序 preprocess ops、input size、conf/NMS 阈值。

### 最小调用示例

```python
scene = scene_analyzer.analyze(item, trace_id)
quality = quality_estimator.assess(item, trace_id)
strategy = decision_engine.plan(scene, quality)
```

三个结果的 frame_id 和 trace_id 必须与当前帧一致。

### 资源交付

- 场景/质量/决策代码、配置和单元测试；
- 场景模型权重共享位置、SHA256、`base_split_v1`、Macro-F1 和混淆矩阵；
- 固定策略与决策策略使用同一检测权重、同一 test split 的消融结果。

### 错误与 fallback

- 无法确定场景时返回 `unknown` 和稳定 warning code，不虚构类别；
- 决策未知时可以明确请求 `baseline`，这属于决策回退；
- Router 的实际降级由 Pipeline 记录，DecisionEngine 不伪造 resolved detector；
- 阈值和 confidence 必须有限且处于 Contract 允许范围。

### 当前状态与正式替换

`BaselineSceneAnalyzer`、`BasicQualityEstimator` 和 `RuleBasedPlanner` 是 reference：分别依赖元数据/文件名、图像统计和规则，不代表正式四类分类精度或学习式决策。`scene_v1` 已完成固定 test、资源登记和 CPU ONNX Runtime 对齐；`decision_v1` 已完成 train/val 的已知 IR/SAR 模态路由、资源登记和 CPU ONNX Runtime 对齐。`pipeline.formal.build_formal_pipeline(runtime="onnx")` 已通过 typed CPU ONNX adapter 实际调用 Scene、Decision 与 IR/SAR Detector；`hybrid_onnx` 保留为兼容路径。`strategy_ablation_v1` 已在同一 test 与同一检测权重下完成，`decision_v1` 低于 `rule_decision_v1`，所以不晋级且不在 test 上调参。无权重 Demo 的默认装配仍保留 reference。正式终态还需 train/val 收益监督的策略 v2、正式增量 Selector 和 Ascend backend。

晴天、雾天、雨天、遮挡和干扰没有真实监督依据，不得写成 scene 标签或模型已完成能力。

### 验收命令

```powershell
python -m pytest -q tests/test_interfaces.py tests/test_pipeline_v1.py -k "scene or quality or strategy"
```

## 8. 同学 4：目标检测与 mAP

**代码目录**：`detection/`、检测训练/评估/可视化工具和检测报告。

### 模块定位

同学 4 维护可被 Router 选择的检测实现，把图像和精简请求转换为原图像素坐标的结构化检测结果，并向部署岗位交付可追踪的 ONNX。

### 负责

- 训练 `det_ir`、`det_sar`；
- 实现 Detector 和后处理，消费 DetectionRequest；
- 返回原图 xyxy_pixels、DetectionResult、权重、ONNX 和 mAP 报告；
- 有明确配对依据时才评估结果级融合。

### 不负责

- 不改变数据 split、classes 或 manifest；
- 不生成策略；
- 不计算增量 New-mAP/KRR；
- 不宣称未实测设备指标。

### 调用关系

DecisionEngine 只产生 `detector_id`；Pipeline 让 Router 解析具体 Detector，并调用 `detect()`。`DetectionResult` 返回 Pipeline 和 IncrementalSelector；ONNX 与输入输出说明交给同学 6。

### Protocol / 方法签名

```python
Detector.detect(item: ImageInput, request: DetectionRequest) -> DetectionResult
```

每个实现还必须提供稳定的只读 `detector_id`。Detector 不接收完整 `StrategyResult`，也不负责解释 preprocess ops 或 fusion mode。

### 输入

- 已按策略完成预处理的 `ImageInput`；
- `DetectionRequest` 中的 input size、confidence 和 NMS 阈值；
- 从 classes 或数据配置读取的类别顺序。

### 输出

- `DetectionResult.boxes`：原图 `xyxy_pixels`；
- 与 boxes 等长的 scores 和 labels；
- model version、inference time 和稳定 warning code；
- 合法的空检测结果，而不是 `None` 或后端私有对象。

### 最小调用示例

```python
from common.interfaces import Detector

def run_detector(
    detector: Detector,
    item: ImageInput,
    request: DetectionRequest,
) -> DetectionResult:
    return detector.detect(item, request)
```

### 资源交付

- `det_ir`、`det_sar` 及可靠默认 Detector 的代码、配置和权重登记；
- 权重共享位置、SHA256、`base_split_v1`、sensor 子集、比赛计分 mAP50 和辅助 mAP50-95；
- ONNX、opset、输入名/shape/dtype、输出语义和导出命令；
- raw 与候选预处理必须使用同一 split 和同一评估口径。

### 错误与 fallback

- 无目标是正常空结果并可附 `empty_detection` warning；
- resize/letterbox 后必须恢复到 `FrameMeta` 原图坐标；
- 后端可恢复失败抛出公共可恢复异常，由 Pipeline 决定 fallback；
- Detector 不静默改用另一权重，也不修改 `requested_detector_id`。

### 当前状态与正式替换

`YoloDetector` adapter 和 `postprocess.py` 是正式基础；`baseline.py` 的亮区检测器只是 smoke reference。`det_ir_v1` 与 `det_sar_v1` 已完成固定 sensor-only test、权重 SHA256、PT/ONNX 交付和 CPU ONNX Runtime 对齐，资源登记于 `configs/model_registry.yaml`，指标见 `docs/metrics/`。`pipeline.formal.build_formal_pipeline()` 已完成 SHA 校验、Scene/Decision 装配和 Router/fallback 集成，并已实际执行两套 detector；reference Pipeline 仍用亮区算法供 CI/Demo。该 smoke 不替代全 test 评估、策略消融或 Ascend 后端验收。

### 验收命令

```powershell
python -m pytest -q tests/test_yolo_backend.py tests/test_pipeline_v1.py -k "detect or rout or fallback"
```

## 9. 同学 5：增量学习

**代码目录**：`incremental/`、增量训练/评估工具、模型版本记录和专项报告。

### 模块定位

同学 5 同时维护在线候选选择和离线增量评估，但两者是不同边界：在线只选样本，离线才训练、比较并决定候选模型是否晋级。

### 负责

- 定义 base/incremental 阶段协议；
- 实现无旧基础样本的输出头扩展、KD/LwF，必要时评估不保存旧样本的 EWC；
- 输出离线 IncrementalEvaluationResult，记录 New-mAP50、KRR、更新时间和晋级决定；
- 保护稳定模型版本。

### 不负责

- 不修改基础 split；
- 不训练初始基础检测器；
- 不实现设备 backend；
- 增量阶段不得读取 base 图像或标签，也不建立旧基础样本 replay buffer；
- 不把在线 SelectionResult 当作训练评估结果。

### 调用关系

在线 Pipeline 将 `ImageInput` 和 `DetectionResult` 交给 IncrementalSelector。离线流程从 incremental manifest、基础模型和候选模型开始，调用 IncrementalEvaluator 并把晋级结果交给模型注册/同学 1；在线 Pipeline 不调用 Evaluator。

### Protocol / 方法签名

```python
IncrementalSelector.select(
    item: ImageInput,
    detections: DetectionResult,
) -> IncrementalSelectionResult

IncrementalEvaluator.evaluate(
    base_model_version: str,
    candidate_model_version: str,
    stage: str,
) -> IncrementalEvaluationResult
```

### 输入

- 在线：当前帧、检测结果和可解释的不确定性规则；
- 离线：基础/候选模型版本、stage、仅由当前规则允许的增量训练数据和评估配置；
- 不自动读取或确认人工标签。

### 输出

- 在线 `IncrementalSelectionResult`：selected、reason、uncertainty、selector version；
- 离线 `IncrementalEvaluationResult`：old mAP50 before/after、KRR、New-mAP50、更新时间、是否晋级和拒绝原因。

### 最小调用示例

```python
selection = selector.select(item, detections)

evaluation = evaluator.evaluate(
    base_model_version="det_ir_v1",
    candidate_model_version="det_ir_incremental_r1",
    stage="incremental_round_1",
)
```

### 资源交付

- stage 协议、输出头扩展、训练配置和随机种子；
- 无蒸馏 baseline、KD/LwF、可选 EWC 的可复现对比；
- 每轮基础/候选模型 ID、新增 class IDs、权重 SHA256、数据版本、New-mAP50、KRR、更新时间和晋级理由。

### 错误与 fallback

- 选样失败不能阻塞当帧检测，可返回未选择结果和 warning；
- 候选数据缺标签时只进入待标注池，不得自动当作真值训练；
- 离线评估不达标时 `promoted=false`，稳定模型版本保持不变；
- 在线 SelectionResult 不能替代离线 EvaluationResult。

### 当前状态与正式替换

`IncrementalEvaluationResult` 的结果 Contract 和公共 Protocol 已定义；在线 metadata Selector 是 reference，正式 Evaluator 尚未实现，无旧数据类别增量、KD/LwF/EWC、New-mAP50 和 KRR 报告尚未交付。赛事增量 AP 统一采用 mAP50，KRR 按 `old_mAP50_after / old_mAP50_before` 计算并允许大于 1；现有字段名保持兼容，Contract、Schema 和序列化已允许 KRR 大于 1，并在 `old_map_before == 0` 时显式失败。正式 Selector 接入后可以替换默认 metadata buffer；离线 Evaluator 不进入逐帧 Pipeline。

### 验收命令

```powershell
python -m pytest -q tests/test_interfaces.py tests/test_contracts_v1.py tests/test_pipeline_v1.py -k incremental
```

## 10. 同学 6：部署与性能测试

**代码目录**：`deployment/`、ONNX/OM 转换工具、板端程序、benchmark 和性能报告。

### 模块定位

同学 6 把同学 3/4/5 的已登记场景、决策、检测和增量候选模型转换成可运行 backend，并将后端私有输入输出适配回现有 Contract；部署不重新定义场景、决策或检测业务语义。

### 负责

- 维护 ONNX 输入输出规范、CPU/ONNX Runtime backend、ATC/ACL 模板；
- 产出单帧 DeploymentTimingResult 与多轮 DeploymentBenchmarkResult；
- 明确区分 CPU、模拟和真实 Ascend 实测结果。

### 不负责

- 不训练模型；
- 不修改场景、决策、检测算法、标签或 split；
- 没有设备时不报告真实板端 FPS。

### 调用关系

上游是已登记的场景/决策/检测/增量候选权重、ONNX/OM、配置和测试输入。部署 backend 位于具体 SceneAnalyzer、DecisionEngine 或 Detector adapter 内部，输出仍为对应公共 Contract；单帧耗时由 Pipeline 汇总，离线 benchmark 提供给同学 1 和比赛报告。

### Protocol / 方法签名

当前没有冻结统一的公开 DeploymentBackend Protocol。ONNX/OM backend 必须实现其所属业务 Protocol，例如：

```python
Detector.detect(item: ImageInput, request: DetectionRequest) -> DetectionResult
```

如确需统一 backend Protocol，必须单独提交 Contracts PR，并同步实现、Schema、测试和调用方，不能在部署目录私自冻结。

### 输入

- 已登记 ONNX/OM、SHA256、opset、输入名、shape、dtype 和预处理说明；
- 固定测试样本、warmup/measured runs、设备与软件版本；
- 对应业务 `ImageInput` 与请求 Contract。

### 输出

- 适配后的 `SceneResult`、`DetectionResult` 等现有业务 Contract；
- 单帧 `DeploymentTimingResult`；
- 多轮 `DeploymentBenchmarkResult`，包含 avg/p95 latency 和 end-to-end FPS；
- ONNX/OM 转换记录、设备信息和可复现命令。

### 最小调用示例

```python
result = detector_backend.detect(item, request)
assert isinstance(result, DetectionResult)
```

后端原始 tensor、ACL buffer 或 Ultralytics Result 不得越过 adapter 进入 Pipeline。

### 资源交付

- ONNX 输入输出规范、导出/检查命令和 SHA256；
- ATC 命令、SoC 版本、CANN/ACL 版本、OM 哈希；
- CPU 与 Ascend 分开的 benchmark JSON/CSV、warmup/measured runs 和设备说明；
- 板端启动步骤、日志、演示视频和已知限制。

### 错误与 fallback

- backend 不可用时允许明确降级 CPU 或 mock，并记录 backend 和 warning；
- fallback 结果不得标记成 Ascend 实测；
- shape/dtype/输出数量不匹配必须失败，不静默截断；
- 单帧 timing 与多轮 benchmark 不能混用统计口径。

### 当前状态与正式替换

当前已有 ONNX 检查、CPU benchmark、通用 Runtime、Scene/Decision/Detector typed adapter，以及四个基础正式模型的固定部署 spec 和 ATC 门禁；`onnx` formal Pipeline 已把三类 ONNX 模型接入，Detector 使用 host NMS 并恢复原图坐标。`scene_v1`、`decision_v1`、`det_ir_v1` 与 `det_sar_v1` 已完成真实 Ascend310B4 ATC、OM、ACL 和单帧正式 Pipeline 验收。顺序单帧 warm benchmark（10 次 warmup、30 次测量）为 IR `14.94 FPS`、SAR `15.14 FPS`；`sensor_v1` 加两份六类别候选的匿名 AUTO 全流程设备验收也已完成，完整读图到结果写出为 `9.76 FPS`。这是候选技术验收已完成的证据，任何 FPS 仍必须标注 backend、设备与统计口径，且不替代检测 mAP、官方 New-mAP50/KRR 或候选晋级。

### 验收命令

```powershell
python -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py -k deployment
```

## 11. 在线与离线调用关系

```text
Data Engineering -> FrameMeta / Dataset / Manifests
Preprocessor -> ImageInput
SceneAnalyzer -> SceneResult
QualityEstimator -> QualityResult
DecisionEngine -> StrategyResult
StrategyResult.detector_id -> DetectorRouter -> Detector
Detector(ImageInput, DetectionRequest) -> DetectionResult
DetectionResult -> IncrementalSelector -> IncrementalSelectionResult
Offline IncrementalEvaluator -> IncrementalEvaluationResult
Deployment backend -> Timing / Benchmark results
```

在线 Pipeline 只编排 `Preprocessor`、`SceneAnalyzer`、`QualityEstimator`、`DecisionEngine`、`DetectorRouter`、`Detector` 与 `IncrementalSelector`。`IncrementalEvaluator` 是离线训练/晋级流程，不得由在线 Pipeline 调用。

离线数据和模型晋级链路为：

```text
受限原始数据 -> audit -> canonical base_split_v1 -> 本机 YOLO/manifest
-> 各岗位训练与固定 test 评估 -> 模型资源登记
-> 候选增量训练 -> IncrementalEvaluator -> promoted/rejected
-> 已验收模型进入 PipelineComponents 或部署导出
```

Dataset 和 manifest 只用于离线读取与追踪，不进入在线 `PipelineResult`；训练标签不得在单帧在线推理中读取。

## 12. 统一错误、warning 与 fallback

- 输入文件不存在或坏图：抛出 InputError，不进入模型链路；
- 模型可恢复错误：Pipeline 记录 warning 后请求 default detector；
- Router 不静默替换 detector；Pipeline 记录 requested_detector_id、resolved_detector_id 和 fallback_reason；
- 决策未知时可请求 baseline，但这属于 StrategyResult 的决策回退；
- 候选增量模型不达标：`promoted=false`，稳定模型版本不变；
- backend 不可用：允许明确 CPU 或 mock fallback，禁止伪造 Ascend 指标；
- 所有在线 fallback 必须保持同一 frame_id 和 trace_id。

warning 是程序可聚合的稳定 code，不是自然语言日志。每项必须是唯一、非空的小写 snake_case，数组保持产生顺序。模块只报告自己发现的问题；Pipeline 汇总 warning 并记录跨模块 fallback。

| 失败位置 | 负责处理者 | 对外结果 |
| --- | --- | --- |
| 数据哈希、标签或 canonical split 不一致 | 数据工具立即失败 | 不生成部分数据集，不自动换 seed |
| Scene/Quality 无法确定 | 对应分析器 | 合法 `unknown`/质量结果与 warning |
| Strategy 无匹配规则 | DecisionEngine | 明确请求 baseline，并标记决策回退 |
| detector ID 不存在 | Pipeline + Router | requested/resolved、fallback reason |
| Detector 可恢复后端失败 | Pipeline | 请求默认 Detector 或返回明确失败 |
| 增量候选不达标 | IncrementalEvaluator | `promoted=false`，稳定版本不变 |
| 设备 backend 不可用 | 部署 adapter + Pipeline | 明确 CPU/mock backend，不伪造 Ascend |

## 13. 正式模型与资源交付契约

正式模型必须先完成资源登记，再进入集成。完整格式和装配示例见 [正式模型接入指南](model_integration_guide.md)，注册文件参照 `configs/model_registry.example.yaml`。

| 字段 | 约束 |
| --- | --- |
| `model_id` | 稳定、唯一、小写 snake_case，并与 Router/注册表 ID 对齐 |
| `owner` | 明确岗位负责人 |
| `module` | `scene/quality/decision/detection/incremental/deployment` 等实际归属 |
| `backend` | `pytorch/onnxruntime/ascend_om` 等真实后端，不写营销名称 |
| `artifact_path` | `artifacts/models/` 下的仓库相对路径 |
| `sha256` | 权重确定后的 64 位小写摘要 |
| `input_size` | `[width, height]`；无固定尺寸时省略 |
| `dataset_version` | 训练/评估使用的冻结数据和 split 版本 |
| `config_path` | 可提交的训练、推理或导出配置 |
| `metrics_path` | 可提交的 JSON/CSV 指标、子集和评估口径 |

此外必须提供版本号、复现命令、依赖/设备、正常结果、空结果和可恢复失败测试。Git 只提交小型配置、哈希和指标，不提交原始数据、大权重、`artifacts/`、`runs/` 或设备缓存。

## 14. 模块验收矩阵

| 岗位 | 详细 README | 公共接口/入口 | 必交内容 | 最小验收 |
| --- | --- | --- | --- | --- |
| 同学 1 | [pipeline/README.md](../pipeline/README.md) | Contracts、factory、V1 Pipeline、Router | 契约/Schema、注册、集成测试、最终 JSON | `python -m pytest -q tests/test_contracts_v1.py tests/test_pipeline_v1.py tests/test_pipeline_factory.py` |
| 同学 2 | [data_pipeline/README.md](../data_pipeline/README.md) | Dataset、Preprocessor、bootstrap | audit、`base_split_v1`、manifest、字段和增强报告 | `python -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_bootstrap.py` |
| 同学 3 | [scene README](../scene_understanding/README.md)、[decision README](../decision/README.md) | SceneAnalyzer、QualityEstimator、DecisionEngine | 模型/配置/指标、Strategy 和消融 | `python -m pytest -q tests/test_interfaces.py tests/test_pipeline_v1.py -k "scene or quality or strategy"` |
| 同学 4 | [detection/README.md](../detection/README.md) | Detector、YOLO adapter | `det_ir/det_sar`、mAP、坐标恢复、ONNX | `python -m pytest -q tests/test_yolo_backend.py` |
| 同学 5 | [incremental/README.md](../incremental/README.md) | IncrementalSelector、IncrementalEvaluator | stage、无旧基础样本类别增量、KD/LwF/EWC、New-mAP/KRR 和晋级记录 | `python -m pytest -q tests/test_interfaces.py tests/test_contracts_v1.py -k incremental` |
| 同学 6 | [deployment/README.md](../deployment/README.md) | 业务 adapter、Timing/Benchmark Contract | ONNX/OM、环境、benchmark、板端步骤 | `python -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py -k deployment` |

每个岗位还必须满足 [任务清单](issue_backlog.md) 中对应交付卡。模块 README 说明内部实现，本文档冻结跨模块边界；两者冲突时先以 Python Contract/Protocol 和 Schema 为真源，再由同学 1 组织契约 PR 修正文档。
