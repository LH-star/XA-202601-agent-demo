# Common：Contracts v1 与跨模块接口

`common/` 是各业务模块共同依赖的边界层。业务代码应从
`common.contracts` 导入公共数据类型，从 `common.interfaces` 导入行为接口；
`common.contracts_v1` 是版本定义位置，不是业务模块的日常导入入口。

## 当前状态

`common/` 是项目的正式基础，已经定义 Contracts v1、Protocol、领域错误和安全序列化。
这里负责稳定跨模块的数据形状、调用方向和失败语义，不包含任何岗位的私有模型实现，
也不代表正式场景模型、正式 IR/SAR 检测器、增量学习成果或 Ascend 部署已经完成。

主要入口如下：

- `common.contracts`：稳定导出 `FrameMeta`、`ImageInput` 和各类结果 Contract。
- `common.interfaces`：定义 Pipeline 调用的 Protocol。
- `common.errors`：定义 `ContractError` 等可识别的领域错误。
- `common.serialization`：把公共结果转换为标准 JSON 值。

更完整的字段与链路说明见
[模块接口契约](../docs/module_contracts.md)，正式组件的注册方法见
[正式模型接入指南](../docs/model_integration_guide.md)。

## 上一版与当前版

本次加固不要求岗位负责人改名或重写调用入口。以下 Protocol 方法签名保持不变：

- `Preprocessor.process(item, ops) -> ImageInput`
- `SceneAnalyzer.analyze(item, trace_id) -> SceneResult`
- `QualityEstimator.assess(item, trace_id) -> QualityResult`
- `DecisionEngine.plan(scene, quality) -> StrategyResult`
- `Detector.detect(item, request) -> DetectionResult`
- `DetectorRouter.resolve(detector_id) -> Detector`
- `IncrementalSelector.select(item, detections) -> IncrementalSelectionResult`
- `IncrementalEvaluator.evaluate(base_model_version, candidate_model_version, stage) -> IncrementalEvaluationResult`

比赛评分新增稳定函数 `calculate_krr(old_map_before, old_map_after)`。它按 mAP50 计算
`old_map_after / old_map_before`，因此 KRR 可以大于 1；当
`old_map_before == 0` 时抛出 `ContractError`，不得输出 NaN 或 Infinity。

新增的 `SceneDescriptionResult` 是独立、可序列化的审计结果，不改变现有
`PipelineResult` 字段。它完整记录结构化场景、质量分数、来源模型版本和
`weather=unknown`；当前没有天气监督标签，任何生产者都不得把图像质量或场景类别猜成天气真值。

兼容级别是：**签名兼容、行为约束变严格**。方法名和结果字段继续兼容；
但过去可能被默默接受的非法输入，现在会在 Contract 构造或边界校验时抛出
`ContractError`。迁移时不要捕获后继续伪造成功结果，应修正生产者输出，或按 Pipeline
既定 fallback 规则处理。

业务实现继续使用稳定导入：

```python
from common.contracts import ImageInput, SceneResult
from common.interfaces import SceneAnalyzer
```

不要在岗位目录复制 dataclass，也不要从 `common.contracts_v1` 建立新的业务依赖。
Pipeline 边界只接收 `common.contracts` 导出的对象，不接收岗位自建字典或同名类型。

## 输入、数值与警告迁移规则

### 保留 FrameMeta

`Preprocessor` 可以替换 `ImageInput.image`，例如完成缩放、归一化或增强；但必须完整保留
原 `FrameMeta`。建议构造新 `ImageInput` 时直接复用 `item.meta`，不要根据处理后图像
重建元数据，也不要改写 `frame_id`、数据 split、原始尺寸、哈希或处理版本。

### 公共数值

公共数值字段拒绝 `bool`、`NaN`、`Infinity`、非数值和越界值。这里的 `bool` 也包括
`numpy.bool_`；复数、数值字符串和其他看似可转换的对象同样不是合法公共数值。
合法 NumPy 标量仅限实数整数/浮点标量，并应在输出或序列化边界规范为 Python
`int`/`float`。不要把数组包装成“单值”绕过校验。

### warnings

`warnings` 必须是无重复的 `tuple[str, ...]`。每个 warning 都必须是非空
`snake_case` 代码，例如 `unknown_scene`；空字符串、自然语言、大小写混合或重复项都会
被拒绝。生产者应先去重，再构造 Contract，而不是依赖下游修复。

### 私有运行时对象

除仅用于在线图像处理边界、且不会进入 JSON 的 `ImageInput.image` 外，可序列化的公共
Contract 不得携带私有 tensor、图像 `ndarray` 或设备缓冲。模型框架对象应在岗位
adapter 内转换为 Contracts v1 的标准字段后再返回。

## 安全序列化

跨进程、写文件或返回 API 前，使用 `common.serialization.to_dict()` 或
`common.serialization.dumps_json()`，不要直接对 dataclass、NumPy 对象或模型结果调用
宽松的 `json.dumps()`。

安全序列化具有以下边界：

- 拒绝 `NaN`、`Infinity` 等非有限浮点；
- 拒绝任何 `ndarray`，避免把图像或大数组意外写入结果；
- 把 `Enum`、`Path`、dataclass 和合法 NumPy 标量转换为标准 JSON 值；
- 把 tuple 转为 JSON array，并要求字典键为非空字符串；
- `dumps_json()` 使用严格 JSON 设置，输出可由标准 JSON 解析器读取。

`ImageInput.image` 只用于内存中的处理链路；需要记录结果时，应序列化结果 Contract，
而不是序列化原图。

## 负责人需要操作

### SceneAnalyzer / QualityEstimator / DecisionEngine

- 保持 `analyze()`、`assess()`、`plan()` 的现有签名，返回 `common.contracts` 对象。
- 检查所有分数为有限且在字段规定范围内，warnings 在构造前去重并转成 snake_case tuple。
- 保留同一帧的 `frame_id`、`trace_id`，为结果填写可追溯的模型或策略版本。
- 不把框架 tensor、特征图或模型私有字典放进公共结果。

### Detector

- 保持 `detect(ImageInput, DetectionRequest)`，输出原图坐标系的 `DetectionResult`。
- 显式填写经过登记的 `model_version`；不得从 `model.pt`、`best.pt` 等文件名猜测版本。
- 在返回前把 boxes、scores、labels 和耗时转换为 Contract 接受的标量/tuple，并确保
  数量对齐、分数和耗时有限。
- Router 只按稳定 `detector_id` 解析实现，Detector 不接收完整私有策略对象。

### IncrementalSelector

- 在线 `select()` 只判断当前样本是否进入候选池，并返回
  `IncrementalSelectionResult`。
- `reason`、`selector_version`、warnings 和 `trace_id` 必须可追溯且满足 Contract。
- 在线 select 不触发离线训练，也不调用 `IncrementalEvaluator`；Evaluator 只属于离线
  候选模型评估和晋级流程。

### Deployment

- 计时与 benchmark 使用 `DeploymentTimingResult`、`DeploymentBenchmarkResult`，并经
  `common.serialization` 输出标准 JSON。
- 明确记录 backend、模型版本、warmup/measured runs 和有限的毫秒/FPS 数值。
- CPU、mock 与真实 Ascend 结果必须分开标注；没有设备实测时不得声称 Ascend 已完成。
- adapter 内消化 ONNX、ACL 或设备缓冲，不把这些私有对象放入公共 Contract。

## 验收

迁移公共 Contract 或序列化边界后，至少运行：

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py tests/test_serialization_v1.py
```

岗位模块还应运行自己的 Protocol、组件和 Pipeline 集成测试。若新增字段或改变公开语义，
先更新版本定义、Schema 与契约测试，再同步接口文档和调用方。
