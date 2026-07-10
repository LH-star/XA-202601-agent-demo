# XA-202601 六人模块边界与接口契约

本文档是六个岗位之间的接口约定，回答每个模块“负责什么、不负责什么、被谁调用、调用谁、输入什么、输出什么”。模块内部实现可以替换，跨模块字段不得自行改变。

## 1. 契约状态与兼容原则

当前仓库已经有可运行 MVP，公共 Python 数据类位于 `common/contracts.py`。本文件同时记录：

- **当前运行契约**：代码现在实际使用的字段；
- **目标比赛契约 v1**：六人联调时统一使用的外部 JSON；
- **迁移规则**：避免文档提前宣称代码已经实现目标字段。

在目标契约正式写入 `common/contracts.py` 并通过契约测试前，现有 Pipeline 继续使用当前运行契约。任何迁移必须通过独立 PR 完成。

### 1.1 当前字段到目标 JSON 的映射

| 当前 Python 字段 | 目标 JSON 字段 | 转换规则 |
| --- | --- | --- |
| `ImageInput.image_id` | `frame_id` | 直接映射 |
| `ImageInput.source_path` | `image_path` | `Path` 转字符串 |
| `ImageInput.sensor_hint` | `sensor_type` | `ir/sar` 统一转 `IR/SAR` |
| `SceneResult.scene_type` | `scene_label` | 直接映射 |
| `SceneResult.sensor_type` | `sensor_type` | `ir/sar/unknown` 转大写枚举 |
| `SceneResult.confidence` | `scene_confidence` | 范围 `[0,1]` |
| `StrategyResult.preprocessing_mode` | `preprocess_ops` | 单字符串转换为字符串数组 |
| `StrategyResult.detector_name` | `detector_id` | 目标值为 `det_ir/det_sar/det_late_fusion/baseline` |
| `StrategyResult.input_size` | `input_size` | `(width,height)` 转 `[width,height]` |
| `StrategyResult.confidence_threshold` | `conf_threshold` | 范围 `[0,1]` |
| `StrategyResult.nms_threshold` | `nms_threshold` | 范围 `[0,1]` |
| `DetectionResult.inference_time` | `inference_time_ms` | 秒乘以 1000 |

## 2. 通用约定

- JSON 字段使用 `snake_case`。
- `sensor_type`：`IR`、`SAR`、`UNKNOWN`。
- `scene_label`：`air`、`sea`、`urban`、`forest`、`unknown`。
- `split`：`train`、`val`、`test`、`incremental`。
- 图像尺寸统一写作 `[width, height]`。
- 检测框使用原图像素坐标 `xyxy`：`[x_min,y_min,x_max,y_max]`。
- `scores`、置信度和阈值范围为 `[0,1]`。
- 时间字段必须带单位后缀；跨模块 JSON 统一使用毫秒 `_ms`。
- 目标类别名称只从 `classes.txt` 或数据集配置读取。
- 每次 Pipeline 调用必须生成 `trace_id`。

## 3. 核心 JSON Schema 样例

以下均为可直接解析的 JSON 样例，不是伪代码。

### 3.1 FrameMeta

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "image_path": "artifacts/yolo_dataset/images/test/ir_r1_base_air_000010.png",
  "label_path": "artifacts/yolo_dataset/labels/test/ir_r1_base_air_000010.txt",
  "sensor_type": "IR",
  "scene_label": "air",
  "split": "test",
  "width": 640,
  "height": 512,
  "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "process_version": "raw"
}
```

### 3.2 SceneResult

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "scene_label": "air",
  "sensor_type": "IR",
  "scene_confidence": 0.93,
  "model_version": "scene-mobilenet-v1",
  "warnings": []
}
```

### 3.3 QualityResult

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "blur_score": 0.12,
  "contrast_score": 0.74,
  "noise_score": 0.21,
  "brightness_score": 0.61,
  "quality_level": "high",
  "warnings": []
}
```

质量分数描述图像属性，不代表晴天、雾天、雨天、遮挡或干扰等监督标签。

### 3.4 StrategyResult

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "detector_id": "det_ir",
  "preprocess_ops": ["raw"],
  "input_size": [640, 512],
  "conf_threshold": 0.25,
  "nms_threshold": 0.45,
  "fusion_mode": "none",
  "fallback_used": false,
  "strategy_version": "decision-v1"
}
```

### 3.5 DetectionResult

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "boxes": [[101.0, 88.0, 220.0, 236.0]],
  "labels": [0],
  "scores": [0.91],
  "coordinate_format": "xyxy_pixels",
  "model_version": "det-ir-v1",
  "inference_time_ms": 18.7,
  "warnings": []
}
```

### 3.6 IncrementalEvaluationResult

```json
{
  "stage": "incremental_round_1",
  "base_model_version": "det-ir-v1",
  "candidate_model_version": "det-ir-inc-r1",
  "method": "replay_kd",
  "old_map_before": 0.4121,
  "old_map_after": 0.3904,
  "krr": 0.9473,
  "new_map": 0.5362,
  "update_time_s": 184.3,
  "promoted": true,
  "rejection_reason": null
}
```

### 3.7 DeploymentTimingResult

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "backend": "cpu_onnxruntime",
  "model_versions": ["scene-mobilenet-v1", "decision-v1", "det-ir-v1"],
  "stage_times_ms": {
    "load": 2.1,
    "preprocess": 1.8,
    "scene": 7.4,
    "decision": 0.3,
    "detection": 18.7,
    "postprocess": 1.2
  },
  "total_time_ms": 31.5,
  "end_to_end_fps": 31.75,
  "warmup_runs": 10,
  "measured_runs": 100
}
```

### 3.8 PipelineResult

```json
{
  "trace_id": "4d2f9e61-b690-4d30-a357-19ae8b7cb38c",
  "frame_id": "ir_r1_base_air_000010",
  "scene": {
    "scene_label": "air",
    "sensor_type": "IR",
    "scene_confidence": 0.93
  },
  "quality": {
    "blur_score": 0.12,
    "contrast_score": 0.74,
    "noise_score": 0.21,
    "brightness_score": 0.61,
    "quality_level": "high"
  },
  "strategy": {
    "detector_id": "det_ir",
    "preprocess_ops": ["raw"],
    "input_size": [640, 512],
    "conf_threshold": 0.25,
    "nms_threshold": 0.45,
    "fusion_mode": "none"
  },
  "detections": {
    "boxes": [[101.0, 88.0, 220.0, 236.0]],
    "labels": [0],
    "scores": [0.91],
    "model_version": "det-ir-v1"
  },
  "total_time_ms": 31.5,
  "end_to_end_fps": 31.75,
  "warnings": []
}
```

## 4. 同学 1：系统架构与集成

**负责目录**：`common/`、`pipeline/`、公共配置和集成测试。

### 负责

- 维护公共契约、配置、随机种子、日志和模型版本规则；
- 实现 Pipeline Controller，串联数据、场景、质量、决策、检测、增量缓冲和 backend；
- 生成 `trace_id`，记录 fallback、warning、阶段耗时和端到端 FPS；
- 建立契约测试、集成测试和发布验收入口。

### 不负责

- 不训练场景模型和检测模型；
- 不实现 Replay/KD/EWC 算法；
- 不修改数据标签或 split；
- 不代替部署岗位实现 ATC/ACL 内部逻辑。

### 输入与输出

- 输入：`FrameMeta`、图像、各模块实现或 backend；
- 输出：`PipelineResult`、日志、模型版本引用和全链路计时；
- 被调用者：CLI、演示程序、部署 backend；
- 调用：同学 3 场景/决策、同学 4 检测、同学 5 增量缓冲、同学 6 backend。

## 5. 同学 2：数据审计与数据工程

**负责目录**：`data_pipeline/`、`tools/audit_dataset.py`、`tools/prepare_yolo_dataset.py`、`tools/make_processed_yolo_dataset.py`、manifest 构建工具与数据文档。

### 负责

- 原始数据只读审计、标注校验、SHA256 和尺寸统计；
- 固定 seed 的防泄漏划分；
- YOLO 标准目录、dataset.yaml 和 split manifest；
- IR/SAR 单模态候选处理；
- detection/classification 公共 Dataset；
- 场景和增量学习 manifest。

### 不负责

- 不训练或选择最终模型；
- 不假设 IR/SAR 已空间配准；
- 不做无证据同步增强；
- 不把天气、遮挡或干扰创建为监督标签；
- 不修改原始数据。

### 输入与输出

- 输入：原始图像、YOLO 标签、`classes.txt`；
- 输出：`FrameMeta`、`data_manifest.csv`、`split_manifest.csv/json`、YOLO Dataset、场景/增量 manifest；
- 被调用者：同学 1、3、4、5；
- 调用：文件系统和公共配置，不调用模型模块。

## 6. 同学 3：场景认知、质量评估与任务决策

**负责目录**：`scene_understanding/`、`decision/`。

### 负责

- 四类 Scene Model：`air/sea/urban/forest`；
- 读取或识别 `IR/SAR`；
- blur、contrast、noise、brightness 质量评估；
- 输出独立 `StrategyResult`，选择检测器、阈值、输入尺寸和预处理；
- 固定策略与决策策略的消融实验。

### 不负责

- 不训练检测器；
- 不修改 detection 后处理；
- 不创造没有标注依据的天气类别；
- 不实现增量学习或部署 backend。

### 输入与输出

- 输入：图像、`FrameMeta`、场景模型和策略配置；
- 输出：`SceneResult`、`QualityResult`、`StrategyResult`；
- 被调用者：同学 1 Pipeline；
- 调用：同学 2 Dataset/manifest；其策略由同学 4 检测模块消费。

## 7. 同学 4：目标检测与 mAP

**负责目录**：`detection/` 和检测训练、评估、可视化工具。

### 负责

- 分别训练 `det_ir` 和 `det_sar`；
- 消费 `StrategyResult`，选择模型、阈值和输入尺寸；
- NMS、置信度过滤、坐标恢复和可视化；
- Precision、Recall、mAP50、mAP50-95 报告；
- 导出供同学 6 验证的 ONNX；
- 有明确配对依据时才考虑结果级融合。

### 不负责

- 不改变数据 split 或 classes；
- 不负责场景分类和策略生成；
- 不负责 New-mAP/KRR；
- 不宣称未实测的 310B FPS。

### 输入与输出

- 输入：图像、`StrategyResult`、dataset.yaml、模型版本；
- 输出：`DetectionResult`、权重、ONNX、mAP 报告和可视化；
- 被调用者：同学 1 Pipeline、同学 5 增量学习、同学 6部署；
- 调用：同学 2 数据集和同学 3 策略。

## 8. 同学 5：增量学习

**负责目录**：`incremental/`。

### 负责

- base/incremental 数据阶段协议；
- Replay baseline；
- Replay + Knowledge Distillation；
- KRR 不足时再评估 EWC；
- 记录旧类 mAP 前后变化、新类 New-mAP、KRR、更新时间和模型版本；
- 候选模型达标后才允许晋级。

### 不负责

- 不修改基础数据 split；
- 不训练初始基础检测器；
- 不实现设备 backend；
- 不自行覆盖稳定权重。

### 输入与输出

- 输入：基础检测器、incremental manifest、回放样本元数据、评估门槛；
- 输出：`IncrementalEvaluationResult`、候选权重、版本注册记录；
- 被调用者：同学 1 Pipeline/模型注册、同学 6部署；
- 调用：同学 2 manifest 和同学 4 检测训练/评估能力。

## 9. 同学 6：部署与性能测试

**负责目录**：`deployment/`。

### 负责

- ONNX 输入输出规范与一致性检查；
- CPU/ONNX Runtime backend；
- ATC 转换模板和 AscendCL backend 接口；
- 拿到设备后完成 ONNX→OM、ACL、可选 INT8 验证；
- 完整 Pipeline 分阶段耗时、P50/P95 和 FPS；
- 区分 CPU 模拟结果和真实 310B 实测结果。

### 不负责

- 不训练模型；
- 不修改场景、决策和检测算法；
- 不修改数据集；
- 没有 310B/CANN 环境时不报告板端 FPS。

### 输入与输出

- 输入：scene/detection ONNX、输入输出规范、模型版本和样例数据；
- 输出：backend、OM（有设备时）、`DeploymentTimingResult`、部署报告；
- 被调用者：同学 1 Pipeline；
- 调用：同学 3/4 导出的模型和公共契约。

## 10. 调用关系总览

```text
同学 2 Data Engineering
    -> FrameMeta / Dataset / Manifests
    -> 同学 3 Scene + Quality + Decision
    -> 同学 4 Detection
    -> 同学 5 Incremental Learning

同学 3 StrategyResult -> 同学 4 Detector Router
同学 4 Base Model -> 同学 5 Incremental Learner
同学 3/4/5 Model Versions -> 同学 6 Backend
同学 1 Pipeline 调用全部在线模块并形成 PipelineResult
```

## 11. 失败与 fallback 契约

- 输入图像无效：返回明确输入错误，不进入模型链路；
- 场景模型可恢复失败：返回 `unknown`、低置信度和 warning；
- 决策失败：使用固定安全尺寸、默认阈值和匹配传感器的检测器；
- 主检测器失败：允许 baseline/备用 backend，但必须记录 warning 和真实 `model_version`；
- 候选增量模型不达标：`promoted=false`，稳定模型版本不变；
- 部署 backend 不可用：允许 CPU backend，禁止伪造 Ascend 指标；
- 所有 fallback 必须保留同一 `trace_id`。
