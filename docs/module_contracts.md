# XA-202601 六人模块边界与接口契约

本文档定义项目模块的职责、非职责、调用关系和跨模块数据格式。模块内部可替换，公共契约字段、单位和错误语义不得自行修改。

## 1. Contracts v1 状态

当前仓库有可运行 MVP，旧运行类型位于 `common/contracts.py`。Contracts v1 的实施分三步：

1. PR1 新增 `common/contracts_v1.py`、`common/interfaces.py`、序列化规则、11 个 JSON Schema 和契约测试；当前 Pipeline 行为保持不变。
2. PR2 将 Pipeline、baseline、YOLO adapter 和 Demo 一次性迁移到 v1；`common/contracts.py` 删除 legacy dataclass 并稳定重新导出 Contracts v1。
3. PR3 增加配置、模型注册、CPU backend、CI 与自动门禁。

业务代码在 PR2 之后只能使用：

```python
from common.contracts import PipelineResult
```

`common/contracts_v1.py` 保留为版本定义文件；业务模块不长期直接导入它。

## Contracts v1 过渡期导入规则

- `common/contracts.py` 是当前可运行 MVP 的旧类型入口；`common/contracts_v1.py` 是已冻结的 v1 定义入口。
- Pipeline、baseline、YOLO adapter 与 demo 尚未迁移到 v1；这项系统迁移属于 PR2，不在 Contracts v1 PR1 范围内。
- 在 PR1 到 PR2 的短暂过渡期，新建的、仅面向 v1 的模块可以显式导入定义，例如：

  ```python
  from common.contracts_v1 import DetectionResult
  ```

  这只是临时规则。禁止复制 dataclass、重新声明同名类型，或维护 legacy/v1 的双重字段映射。
- PR2 完成后，业务模块统一改为稳定公共入口，例如：

  ```python
  from common.contracts import DetectionResult
  ```

- 届时 `common/contracts.py` 负责稳定再导出，`common/contracts_v1.py` 继续只承担版本定义；业务代码不再长期依赖版本定义文件。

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

## 4. 系统架构与集成

**负责目录**：`common/`、`pipeline/`、公共配置和集成测试。

### 负责

- 维护公共契约、配置、随机种子、日志和模型版本规则；
- 编排在线 Pipeline，生成 trace_id、阶段耗时、warning 和 fallback 记录；
- 维护契约测试、集成测试与发布验收入口；
- 在 PR2 实现 Router、实际预处理调用和 fallback 记录。

### 不负责

- 不训练场景、检测或增量学习模型；
- 不修改数据标签和 split；
- 不实现设备后端内部算法。

## 5. 数据审计与数据工程

**负责目录**：`data_pipeline/`、数据类 `tools/` 和数据文档。

### 负责

- 原始数据只读审计、标注校验、SHA256 和尺寸统计；
- 固定 seed 的防泄漏划分、YOLO 标准目录和 manifest；
- IR/SAR 独立候选处理、公共 Dataset、场景和增量 manifest。

### 不负责

- 不训练或选择最终模型；
- 不假设 IR/SAR 空间配准；
- 不做无证据同步增强或虚构监督标签；
- 不修改原始数据。

## 6. 场景认知、质量评估与任务决策

**负责目录**：`scene_understanding/`、`decision/`。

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

## 7. 目标检测与 mAP

**负责目录**：`detection/` 和检测训练、评估、可视化工具。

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

## 8. 增量学习

**负责目录**：`incremental/`。

### 负责

- 定义 base/incremental 阶段协议；
- 实现 Replay、Replay + KD，必要时评估 EWC；
- 输出离线 IncrementalEvaluationResult，记录 New-mAP、KRR、更新时间和晋级决定；
- 保护稳定模型版本。

### 不负责

- 不修改基础 split；
- 不训练初始基础检测器；
- 不实现设备 backend；
- 不把在线 SelectionResult 当作训练评估结果。

## 9. 部署与性能测试

**负责目录**：`deployment/`。

### 负责

- 维护 ONNX 输入输出规范、CPU/ONNX Runtime backend、ATC/ACL 模板；
- 产出单帧 DeploymentTimingResult 与多轮 DeploymentBenchmarkResult；
- 明确区分 CPU、模拟和真实 Ascend 实测结果。

### 不负责

- 不训练模型；
- 不修改场景、决策、检测算法、标签或 split；
- 没有设备时不报告真实板端 FPS。

## 10. 调用关系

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

## 11. fallback 规则

- 输入文件不存在或坏图：抛出 InputError，不进入模型链路；
- 模型可恢复错误：PR2 记录 warning 后请求 default detector；
- Router 不静默替换 detector；Pipeline 记录 requested_detector_id、resolved_detector_id 和 fallback_reason；
- 决策未知时可请求 baseline，但这属于 StrategyResult 的决策回退；
- 候选增量模型不达标：`promoted=false`，稳定模型版本不变；
- backend 不可用：允许明确 CPU 或 mock fallback，禁止伪造 Ascend 指标；
- 所有在线 fallback 必须保持同一 frame_id 和 trace_id。
