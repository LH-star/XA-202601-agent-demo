# XA-202601 Contracts v1 统一接口设计

## 1. 文档目标

本 RFC 冻结 XA-202601 的 Contracts v1、Python Protocol、JSON 序列化规则和 JSON Schema 边界，使各模块能够独立实现并通过统一契约联调。

PR1 只完成以下内容：

- 定义 Contracts v1 数据类型；
- 定义模块 Protocol；
- 定义 JSON 序列化规则；
- 定义 JSON Schema；
- 提供契约测试；
- 更新接口文档。

PR1 保持当前 Pipeline、baseline、YOLO adapter、Demo CLI 和 incremental buffer 的运行行为不变。现有调用方到 Contracts v1 的迁移由 PR2 一次性完成。

## 2. 设计原则

1. `common/contracts_v1.py` 是 Contracts v1 类型定义的唯一位置。
2. `common/contracts.py` 是业务代码稳定公共导入入口。
3. PR1 新增 v1 定义，但现有业务代码继续使用当前 `common/contracts.py`。
4. PR2 删除 `common/contracts.py` 中的 legacy dataclass，并从该文件统一重新导出 Contracts v1。
5. PR2 完成后，业务代码只允许从 `common.contracts` 导入，`common/contracts_v1.py` 继续作为明确的版本定义文件保留。
6. Python 字段名与 JSON 字段名一致，不维护长期双字段映射。
7. 所有可序列化契约包含 `contract_version = "1.0"`。
8. 在线单帧结果同时包含相同的 `frame_id` 和 `trace_id`。
9. `sensor_type` 统一为 `IR/SAR/UNKNOWN`；`scene_label` 统一为 `air/sea/urban/forest/unknown`。
10. 检测框统一使用原图像素 `xyxy`，`coordinate_format` 固定为 `xyxy_pixels`。
11. 跨模块耗时统一使用毫秒，并以 `_ms` 结尾。
12. 图像像素只存在于 Python 内存对象，不进入 JSON。
13. warnings 使用有序、唯一、非空的 snake_case 代码数组；程序不得依赖自然语言 warning 文本。
14. PR2 合并后不保留 legacy dataclass、双字段映射或双业务导入入口。

业务代码的标准导入方式为：

```python
from common.contracts import PipelineResult
```

## 3. 标识符与公共枚举

### 3.1 contract_version

Contracts v1 固定使用：

```text
1.0
```

JSON Schema 使用 `const: "1.0"`。

### 3.2 frame_id 与 trace_id

- `frame_id` 标识输入帧或数据样本；
- `trace_id` 标识一次在线 Pipeline 执行；
- `FrameMeta` 是持久样本信息，不包含 `trace_id`；
- Controller 为每次运行创建 `trace_id`；
- 同一次执行产生的所有在线结果必须拥有相同 `frame_id` 和 `trace_id`；
- fallback 不得更换 `frame_id` 或 `trace_id`；
- manifest 不保存一次运行产生的 `trace_id`。

### 3.3 枚举

```python
class SensorType(str, Enum):
    IR = "IR"
    SAR = "SAR"
    UNKNOWN = "UNKNOWN"


class SceneLabel(str, Enum):
    AIR = "air"
    SEA = "sea"
    URBAN = "urban"
    FOREST = "forest"
    UNKNOWN = "unknown"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    INCREMENTAL = "incremental"
```

`Split` 保留在 Contracts v1，因为 `FrameMeta` 需要记录数据来源。它只用于追踪，不参与在线模型路由或任务决策。现有 manifest 继续保存字符串值。

## 4. 序列化规则

新增 `common/serialization.py`，提供统一 `to_dict()` 或等价函数。

允许递归处理：

- dataclass；
- Enum；
- Path；
- tuple；
- list；
- dict；
- NumPy 标量；
- Python 基础类型和 `None`。

序列化 dict 时，所有 key 必须是非空字符串。遇到整数、Enum 或其他类型的 key 时抛出 `ContractError`，不得隐式调用 `str(key)`。

禁止序列化 `numpy.ndarray`。若递归路径中遇到 ndarray，必须抛出 `ContractError`，不得自动调用 `array.tolist()`。

因此：

- `ImageInput` 不可序列化；
- 图像像素不得进入任何 JSON；
- Detection adapter 必须在契约边界将 ndarray 转换为 tuple；
- `DetectionResult.boxes` 使用 tuple of 4-tuples；
- `scores` 和 `labels` 使用 tuple；
- tuple 在 JSON 输出中转换为数组。

所有 JSON 数值必须有限，不允许 NaN 或 Infinity。

最终 JSON 输出必须使用：

```python
json.dumps(to_dict(result), allow_nan=False)
```

dataclass 校验和 `to_dict()` 负责提前拒绝非有限数值，`allow_nan=False` 是输出标准 JSON 的最后一道保护。

### 4.1 warnings 约束

所有 warnings 字段遵循：

- 每项是非空字符串；
- 使用小写 snake_case，匹配 `^[a-z][a-z0-9_]*$`；
- 不允许重复；
- 保持产生顺序；
- 代码只能依赖 warning code，不依赖自然语言描述。

示例：

```text
unknown_scene
router_default_used
recoverable_backend_error
empty_detection
```

## 5. Contracts v1 数据结构

### 5.1 FrameMeta

字段：

```text
contract_version
frame_id
image_path
label_path
sensor_type
scene_label
split
width
height
sha256
process_version
```

约束：

- `frame_id`、`image_path` 和 `process_version` 非空；
- `label_path` 和 `sha256` 允许为 `null`；
- `width`、`height` 为正整数；
- `sha256` 非空时必须符合 64 位十六进制格式；
- `split` 不得用于在线推理路由。

### 5.2 ImageInput

Python 内存结构：

```text
meta: FrameMeta
image: numpy.ndarray
```

约束：

- image 必须是二维灰度图或三维图像；
- ImageInput 不直接序列化；
- ImageInput 不建立 JSON Schema；
- 所有身份、来源和尺寸信息从 `meta` 读取。

### 5.3 SceneResult

字段：

```text
contract_version
frame_id
trace_id
scene_label
sensor_type
scene_confidence
model_version
warnings
```

`scene_confidence` 为有限数值且范围 `[0,1]`。未知或 fallback 使用现有枚举的 `unknown/UNKNOWN`，不得扩展天气、遮挡或干扰监督类别。

### 5.4 QualityResult

字段：

```text
contract_version
frame_id
trace_id
blur_score
contrast_score
noise_score
brightness_score
quality_level
model_version
warnings
```

四个 score 都是 `[0,1]` 内的有限数值。`quality_level` 为 `low/medium/high/unknown`。质量分数描述图像属性，不是监督场景标签。

### 5.5 StrategyResult

字段：

```text
contract_version
frame_id
trace_id
detector_id
preprocess_ops
input_size
conf_threshold
nms_threshold
fusion_mode
fallback_used
strategy_version
warnings
```

约束：

- `preprocess_ops` 是有序字符串数组；
- `input_size` 固定为 `[width,height]`，两项均为正整数；
- `conf_threshold` 和 `nms_threshold` 范围 `[0,1]`；
- DecisionEngine 生成 `detector_id`；
- DetectorRouter 只消费 `detector_id`；
- Detector 不接收完整 StrategyResult。

`StrategyResult.fallback_used` 只表示 DecisionEngine 是否采用默认决策策略，不表示 Router 是否把请求的 detector 降级为其他实现。Router 降级由 PipelineResult 顶层字段记录。

### 5.6 DetectionRequest

不可变 Python 契约，字段：

```text
contract_version
frame_id
trace_id
input_size
conf_threshold
nms_threshold
```

约束：

- `input_size` 固定为 `[width,height]`，两项均为正整数；
- `conf_threshold` 和 `nms_threshold` 范围 `[0,1]`；
- 不包含 `detector_id`，因为它已由 Router 消费；
- 不包含 `preprocess_ops`，因为它已由 Preprocessor 消费；
- 不包含 `fusion_mode`，因为它由 Pipeline 或 Fusion Adapter 消费。

### 5.7 DetectionResult

字段：

```text
contract_version
frame_id
trace_id
boxes
scores
labels
coordinate_format
model_version
inference_time_ms
warnings
```

约束：

- `boxes`、`scores`、`labels` 长度一致；
- 每个 box 恰好包含 4 个有限数值；
- 坐标使用原图像素 `xyxy`；
- `coordinate_format` 固定为 `xyxy_pixels`；
- scores 为 `[0,1]` 内有限数值；
- labels 为非负整数；
- `inference_time_ms` 为有限非负数；
- 空检测时三个数组都允许为空；
- 不允许携带 YOLO、ONNX Runtime 或 ACL 原始结果对象。

即使 Detector 输入经过 resize，输出 boxes 也必须映射回 `FrameMeta.width/height` 对应的原图坐标。

### 5.8 IncrementalSelectionResult

在线单帧选择结果，字段：

```text
contract_version
frame_id
trace_id
selected
reason
uncertainty_score
selector_version
warnings
```

约束：

- `selected` 为布尔值；
- `reason` 使用稳定枚举或稳定字符串；
- `uncertainty_score` 为 `[0,1]` 内有限数值；
- 该结构替代无上下文的 bool 返回值；
- Selector 只选择候选样本，不执行训练或模型晋级；
- 该结果进入实时 PipelineResult。

候选样本落盘若有需要，由 PR2 另行定义 `IncrementalCandidateSink`，PR1 不强制增加该接口。

### 5.9 IncrementalEvaluationResult

离线增量评估结果，字段：

```text
contract_version
evaluation_id
stage
base_model_version
candidate_model_version
method
old_map_before
old_map_after
krr
new_map
update_time_ms
promoted
rejection_reason
warnings
```

约束：

- 不包含 `frame_id` 或单帧 `trace_id`；
- 使用独立 `evaluation_id`；
- 所有指标为有限数值；
- `update_time_ms` 为有限非负数；
- `promoted = false` 时允许提供明确 `rejection_reason`；
- 不由 IncrementalSelector 构造；
- 不进入实时 PipelineResult。

### 5.10 DeploymentTimingResult

在线单帧计时结果，字段：

```text
contract_version
frame_id
trace_id
backend
model_versions
stage_times_ms
total_time_ms
warnings
```

约束：

- `stage_times_ms` 是阶段名到毫秒数的映射；
- 所有耗时为有限非负数；
- `total_time_ms` 不要求与阶段浮点数之和严格相等；
- `total_time_ms` 不得小于任意单阶段耗时；
- backend 必须区分 `cpu`、`onnxruntime`、`acl`、`mock`、`simulated` 等真实语义。

### 5.11 DeploymentBenchmarkResult

离线多轮性能评测结果，字段：

```text
contract_version
benchmark_id
backend
model_versions
warmup_runs
measured_runs
avg_latency_ms
p95_latency_ms
end_to_end_fps
warnings
```

约束：

- `warmup_runs >= 0`；
- `measured_runs > 0`；
- 延迟和 FPS 都是有限非负数；
- 没有真实 Ascend 设备时，不得生成真实 ACL/Ascend 测量结果；
- 模拟结果必须使用 `mock` 或 `simulated` backend；
- 不进入实时 PipelineResult。

### 5.12 PipelineResult

在线完整结果，字段：

```text
contract_version
trace_id
frame_id
scene
quality
strategy
requested_detector_id
resolved_detector_id
fallback_used
fallback_reason
detections
incremental_selection
timing
warnings
```

一致性约束：

```text
scene.frame_id == frame_id
quality.frame_id == frame_id
strategy.frame_id == frame_id
detections.frame_id == frame_id
incremental_selection.frame_id == frame_id
timing.frame_id == frame_id
```

所有在线子结果的 `trace_id` 必须等于 `PipelineResult.trace_id`。

路由约束：

- `requested_detector_id == strategy.detector_id`；
- `resolved_detector_id` 读取自 Router 返回 Detector 的只读 `detector_id`；
- 未发生 Router 降级时，requested 与 resolved 相同，顶层 `fallback_used = false`，`fallback_reason = null`；
- 发生 Router 降级时，顶层 `fallback_used = true`，`fallback_reason` 必须是非空 snake_case code；
- 顶层 `fallback_used` 只描述 Router 降级，不替代 `strategy.fallback_used` 的决策回退语义。

PipelineResult 不包含 ImageInput、IncrementalEvaluationResult 或 DeploymentBenchmarkResult。warnings 是全链路聚合后的稳定字符串数组。

## 6. Protocol 接口

新增 `common/interfaces.py`，使用 `typing.Protocol` 和 `runtime_checkable`。

```python
class Preprocessor(Protocol):
    def process(
        self,
        item: ImageInput,
        ops: tuple[str, ...],
    ) -> ImageInput:
        ...


class SceneAnalyzer(Protocol):
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        ...


class QualityEstimator(Protocol):
    def assess(self, item: ImageInput, trace_id: str) -> QualityResult:
        ...


class DecisionEngine(Protocol):
    def plan(
        self,
        scene: SceneResult,
        quality: QualityResult,
    ) -> StrategyResult:
        ...


class Detector(Protocol):
    @property
    def detector_id(self) -> str:
        ...

    def detect(
        self,
        item: ImageInput,
        request: DetectionRequest,
    ) -> DetectionResult:
        ...


class DetectorRouter(Protocol):
    def resolve(self, detector_id: str) -> Detector:
        ...


class IncrementalSelector(Protocol):
    def select(
        self,
        item: ImageInput,
        detections: DetectionResult,
    ) -> IncrementalSelectionResult:
        ...


class IncrementalEvaluator(Protocol):
    def evaluate(
        self,
        base_model_version: str,
        candidate_model_version: str,
        stage: str,
    ) -> IncrementalEvaluationResult:
        ...
```

职责边界：

- DecisionEngine 决定 `detector_id`；
- DetectorRouter 只根据 `detector_id` 返回 Detector；
- DetectorRouter 不重新解释 StrategyResult；
- Detector 通过只读 `detector_id` 暴露其稳定实现 ID；
- Detector 只消费 ImageInput 和 DetectionRequest；
- Router 不得静默把不可用 ID 替换成其他 Detector；不可用时抛出可恢复错误；
- PR2 的 Pipeline 捕获该错误、请求 default detector，并记录 resolved ID 与 fallback reason；
- fallback/default detector 行为不写入 PR1 Protocol；
- Pipeline Controller 不注入、不调用离线 IncrementalEvaluator。

`runtime_checkable` 主要检查成员是否存在，不能完整验证参数类型和返回类型。接口测试除 `isinstance()` 外，必须调用最小 Fake 实现并验证真实返回契约。

## 7. 在线数据流

PR2 必须按照以下顺序实现，PR1 只冻结顺序和接口：

```text
ImageInput
→ SceneAnalyzer
→ QualityEstimator
→ DecisionEngine
→ StrategyResult.preprocess_ops
→ Preprocessor.process()
→ DetectorRouter.resolve(strategy.detector_id)
→ 构造 DetectionRequest
→ Detector.detect()
→ IncrementalSelector.select()
→ DeploymentTimingResult
→ PipelineResult
```

执行规则：

- `preprocess_ops` 按数组顺序执行；
- Detector 不感知或重复执行 preprocess_ops；
- `detector_id` 只由 Router 消费；
- Pipeline 从 StrategyResult 提取检测参数构造 DetectionRequest；
- Preprocessor 返回的新 ImageInput 必须保持 `processed.meta == original.meta`；
- Preprocessor 可以改变图像数组，resize 后当前尺寸从数组 shape 读取，不改写持久 FrameMeta；
- Preprocessor 不得改变 frame_id、image_path、split、sensor_type、scene_label 或原始宽高；
- Detector 或后处理必须把 resize 后坐标恢复到 FrameMeta 描述的原图像素坐标；
- 同一次执行始终保持 frame_id 和 trace_id；
- fallback、warning 聚合和 default detector 行为属于 PR2。

## 8. JSON Schema

使用 JSON Schema Draft 2020-12，共 11 个 Schema：

```text
schemas/frame_meta.schema.json
schemas/scene_result.schema.json
schemas/quality_result.schema.json
schemas/strategy_result.schema.json
schemas/detection_request.schema.json
schemas/detection_result.schema.json
schemas/incremental_selection_result.schema.json
schemas/incremental_evaluation_result.schema.json
schemas/deployment_timing_result.schema.json
schemas/deployment_benchmark_result.schema.json
schemas/pipeline_result.schema.json
```

要求：

- 每个 Schema 包含 `$schema` 和稳定 `$id`；
- 明确所有 required 字段；
- 使用 `enum` 或 `const`；
- 数值范围使用 `minimum/maximum`；
- 固定长度 box 同时使用 `minItems: 4` 和 `maxItems: 4`；
- 使用 `additionalProperties: false`；
- warnings items 使用 `minLength: 1`、snake_case `pattern` 和 `uniqueItems: true`；
- PipelineResult 使用 `$ref` 引用在线子结果；
- PipelineResult 不引用 IncrementalEvaluationResult 或 DeploymentBenchmarkResult；
- 不为 ImageInput 建立 Schema。

可以增加 `schemas/common.schema.json` 复用标识符与 warning 定义，但它是共享定义文件，不计入 11 个业务 Schema。若使用共享定义，测试必须正确注册并解析全部 `$ref`。

Schema 验证使用 `jsonschema>=4.0`。它属于全项目接口验收依赖，加入基础 requirements 或独立测试依赖文件。

## 9. PR 边界

### 9.1 PR1：Contracts v1

允许修改：

```text
common/contracts_v1.py
common/interfaces.py
common/serialization.py
common/errors.py
schemas/*.schema.json
requirements.txt 或测试依赖文件
tests/test_contracts_v1.py
tests/test_interfaces.py
tests/test_json_schemas.py
docs/module_contracts.md
```

PR1 不修改：

- 当前 Pipeline；
- baseline 实现；
- YOLO adapter；
- Demo CLI；
- DetectorRouter 实现；
- QualityEstimator 实现；
- fallback 行为；
- incremental buffer；
- 现有运行导入路径。

PR1 必须可独立合并和回滚，原有运行行为保持不变。

### 9.2 PR2：Pipeline v1 迁移

负责：

- 迁移现有调用方到 Contracts v1；
- 删除 `common/contracts.py` 中的 legacy dataclass；
- 由 `common/contracts.py` 稳定重新导出 Contracts v1；
- 统一业务代码从 `common.contracts` 导入；
- 实现 DetectorRouter；
- 实现 QualityResult 生成；
- 执行 preprocess_ops；
- 构造 DetectionRequest；
- 实现在线 Timer；
- 实现 fallback 和 warning 聚合；
- 更新 baseline、YOLO adapter 和 Demo CLI；
- 清理所有旧字段和旧签名。

PR2 合并后不保留 legacy dataclass、双字段映射或业务代码对 `contracts_v1.py` 的直接导入。

### 9.3 PR3：配置、注册和 CI

负责：

- configs；
- 模型注册；
- CPU/smoke backend；
- GitHub Actions；
- PR 模板；
- CODEOWNERS；
- 自动契约门禁；
- 自动 Pipeline smoke test。

这些内容不得混入 PR1。

## 10. PR1 测试要求

严格使用 TDD，每项契约行为先写失败测试，再写最小实现。

PR1 至少覆盖：

1. Enum 合法值；
2. 数值范围和有限性；
3. bbox shape 与坐标格式；
4. boxes/scores/labels 长度一致；
5. 在线结果 frame_id 一致性；
6. 在线结果 trace_id 一致性；
7. DetectionRequest 不包含 detector_id、preprocess_ops 或 fusion_mode；
8. Detector 只接收 DetectionRequest；
9. DetectorRouter 只接收 detector_id；
10. Detector 暴露稳定 detector_id，Pipeline 可记录 resolved_detector_id；
11. Selector 与 Evaluator 返回不同契约；
12. IncrementalEvaluationResult 不进入 PipelineResult；
13. DeploymentBenchmarkResult 不进入 PipelineResult；
14. 合法输出可被 `json.dumps()` 处理；
15. JSON 输出使用 `allow_nan=False`，NaN 和 Infinity 被拒绝；
16. dict 的非字符串 key 和空字符串 key 被拒绝；
17. NumPy ndarray 序列化被拒绝；
18. warnings 非空、snake_case、有序且唯一；
19. Preprocessor 不改变 FrameMeta；
20. PipelineResult 记录 requested/resolved detector 与 Router fallback 原因；
21. fallback_used 为 true 时 fallback_reason 非空；
22. 合法样例通过对应 JSON Schema；
23. 非法字段触发 ContractError；
24. runtime_checkable 不是唯一接口验收；
25. 原有 MVP 与数据工程测试继续通过。

PR1 测试不得要求真实 Pipeline、Router、YOLO、fallback 或模型训练行为。

## 11. 错误边界

- 契约字段非法时抛出 ContractError，不静默修正；
- 序列化遇到 ndarray 时抛出 ContractError；
- 序列化遇到非字符串或空字符串 dict key 时抛出 ContractError；
- 最终 JSON 编码使用 `allow_nan=False`；
- Protocol 只规定输入输出，不硬编码 fallback；
- 输入错误、模型错误、Router default 与 warning 聚合属于 PR2；
- IncrementalEvaluator 的训练失败和晋级门槛由离线实现决定，不在公共契约中硬编码算法。

## 12. 非目标

- 不训练 Scene Model、检测器或增量模型；
- 不实现 Replay、KD 或 EWC；
- 不实现真实 ONNX、OM 或 ACL 推理；
- 不提供 FastAPI、Flask 或 curl；
- 不实现 Pipeline、Router、QualityEstimator 或 fallback；
- 不修改原始数据、split、classes 或 artifacts；
- 不把岗位编号或具体成员写入公共契约语义。

## 13. 完成标准

1. PR1 与 PR2 职责无冲突；
2. `contracts_v1.py` 与 `contracts.py` 的关系明确；
3. 在线结果遵循统一 frame_id 和 trace_id 规则；
4. 所有跨模块时间字段使用 `_ms`；
5. ImageInput 不序列化，ndarray 不进入 JSON；
6. Detector 只接收 DetectionRequest；
7. Router 只接收 detector_id；
8. Selector 与 Evaluator 完全分离；
9. 单帧 Timing 与 Benchmark 分离；
10. PipelineResult 只包含在线结果；
11. 11 个业务 Schema 与 Contracts 一致；
12. 文档不存在重复标题、旧签名或修订残留；
13. PR1 可独立合并、回滚并保持现有运行行为；
14. PipelineResult 可追踪请求 detector、实际 detector 和 Router fallback 原因；
15. Preprocessor 不改变 FrameMeta，DetectionResult 坐标保持原图语义；
16. warnings 和 JSON 输出满足跨语言安全约束；
17. 文档可直接作为 PR1 的实施基线。

## 本次修订摘要

- 修正了 PR1 同时“冻结契约并迁移 MVP”的目标冲突；
- 明确 `contracts_v1.py` 保存版本定义、`contracts.py` 作为稳定业务导入入口；
- 为在线契约统一增加 trace_id，并统一所有耗时字段为毫秒；
- 禁止 ndarray 通用序列化，明确 Detection adapter 在边界转换为 tuple；
- 拆分在线 IncrementalSelectionResult 与离线 IncrementalEvaluationResult；
- 拆分单帧 DeploymentTimingResult 与离线 DeploymentBenchmarkResult；
- Schema 数量由 10 个调整为 11 个业务 Schema；
- 将 Pipeline、Router、fallback、预处理执行和 Demo 迁移明确放入 PR2；
- 将配置、模型注册、CPU backend 和 CI 明确放入 PR3。
- 增加 requested/resolved detector 与 Router fallback 的最终追踪字段；
- 强制 `allow_nan=False`，并拒绝非法 dict key；
- 固定 Preprocessor 的 FrameMeta 身份不变约束和原图坐标恢复规则；
- 固定 warnings 的 snake_case、唯一性和顺序约束。
