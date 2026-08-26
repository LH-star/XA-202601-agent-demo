# 项目总控与系统集成 Pipeline

## 负责人

同学 1，项目总负责人 / 系统架构设计师；负责架构、进度、接口、材料和答辩统筹，不替代其他岗位实现模型训练算法。

## 模块职责

Pipeline 将单帧输入编排为 `SceneResult`、`QualityResult`、`StrategyResult`、`DetectionResult`、`IncrementalSelectionResult`、`DeploymentTimingResult` 与最终 `PipelineResult`。它负责 `trace_id`、阶段耗时、warning、Router fallback 和公共 JSON，不负责训练场景、检测或增量模型。

## 当前状态

`reference_v1`：PR2 已完成 Contracts v1 运行时迁移。参考组件可在真实本地图像上跑通完整单帧链路并输出标准 JSON；它们只用于接口联调、回归测试和演示，不能当作正式模型精度或 Ascend 实测结果。

`formal_v1`：本地正式装配入口已完成。它在构造组件前验证 `configs/model_registry.yaml` 中的资源 SHA256，并已在真实 IR 与 SAR 单帧上实际执行。默认 `pytorch` 使用四个 PT 模型；`hybrid_onnx` 使用 Scene/Decision ONNX 和 PT Detector；`onnx` 使用 Scene、Decision 与 IR/SAR Detector 的 CPU ONNX Runtime adapter，并完成 PT/ONNX 最终检测结果对齐。真实全 ONNX smoke 见 [记录](../docs/metrics/pipeline_onnx_v1_smoke.json)。`strategy_ablation_v1` 已用同一 test 和同一权重完成 `rule_decision_v1` 与 `decision_v1` 的对比，学习策略没有提升，因此保持规则策略为性能基准并不在 test 上调参。它仍包含质量 reference 与增量 selector proxy，不宣称官方增量结果或 Ascend 性能。

### 当前代码与实际作用

- `v1_controller.py`：`V1Pipeline`，通过依赖注入调用已冻结 Protocol，验证身份、构造 `DetectionRequest`、记录时间与 fallback。
- `controller.py`：加载单图为 `FrameMeta/ImageInput`，装配参考场景、质量、决策、检测、增量选择组件。
- `preprocessing.py`：只支持 `raw` 的 Identity Preprocessor，保证不修改 `FrameMeta`。
- `router.py`：精确 ID Router；找不到请求检测器时抛出可恢复错误，由 Pipeline 显式切换默认检测器并写入最终结果。
- `factory.py`：`validate_functional_model_assembly()` 按场景理解、任务决策、目标检测三个功能角色执行装配门禁。
- `formal.py`：读取 registry、先验证本地权重 SHA256、构造正式 Scene/Decision/IR/SAR Detector，并保留 `baseline` 作为未知传感器的显式回退。
- `scene_description.py`：`build_scene_description()` 只从 `SceneResult` 和 `QualityResult` 生成可审计描述，天气固定为 `unknown`。
- `tools/run_pipeline_v1.py`：V1 reference 单图 JSON 联调入口；输出契约正式，但默认组件不是正式比赛模型。
- `tools/run_formal_pipeline.py`：本地正式单图入口；要求显式 `--sensor`，清除文件名 scene hint 后交由像素场景模型推理。
- `tools/run_demo.py`：V1 结果的可视化演示包装器。

当前 reference 链包括元数据场景 baseline、规则决策和亮区检测；正式链已经注入像素场景模型、决策模型和 IR/SAR 检测模型。`BasicQualityEstimator` 是当前正式可解释质量实现，`IncrementalBuffer` 是当前正式在线选择实现；二者均为确定性结构化组件，不冒充监督模型或离线增量训练。

## MVP/reference 边界

- `V1Pipeline`、`PipelineComponents`、Router、模型注册和序列化是正式系统基础，不属于待删除 MVP。
- `build_v1_demo_pipeline()`、`IdentityPreprocessor` 及其默认装配的 Scene/Quality/Decision/Detector/Selector 是 reference 运行链。
- reference 链只用于 CI、接口联调和 Demo；它输出合法 `PipelineResult`，但不代表模型精度或设备性能。
- 正式模型不得修改 `V1Pipeline` 调用顺序，应通过 `PipelineComponents` 替换组件。
- `build_formal_pipeline()` 是本地正式 Scene/Decision/Detector 装配，不替换 `build_v1_demo_pipeline()` 的 reference 默认用途。

**退役条件与长期保留：**`build_v1_demo_pipeline()` 作为无权重 CI、接口联调和 fallback 演示入口继续保留，不再把它的存在视为未完成，因此当前没有整链退役计划。`formal_v1` 已完成 Scene、Decision、IR/SAR Detector、可解释 Quality、metadata-only IncrementalSelector 和 CPU ONNX backend 的本地装配；仅官方增量候选晋级与真实 Ascend backend 属于外部后续。V1 编排器、Router、factory 和模型注册继续作为正式基础。

## 上一版与当前版

**上一版：**Pipeline 只检查预处理前后 `FrameMeta` 的部分字段，最终 warnings 主要记录 Router 或 detector fallback。

**当前版：**

- Protocol 方法签名保持不变，各组件继续实现 `analyze/assess/plan/detect/select` 等既有方法。
- `Preprocessor.process()` 必须保留完整 `FrameMeta` 的全部字段，建议直接复用 `item.meta`；`PipelineResult` 对 `frame_id`/`trace_id` identity 做严格校验。
- `PipelineResult.warnings` 必须是 `tuple[str, ...]`，warnings 必须唯一，每项都是非空 `snake_case` 代码；Pipeline 按 Scene、Quality、Strategy、Detection、Incremental、Timing、Pipeline fallback 的首次出现顺序聚合去重。
- registry 条目必须提供 `version` 和 `reproduce_command`，资源路径必须是仓库相对、POSIX 表示且跨平台安全的可移植路径。
- registry loader 只校验元数据，不加载模型权重；权重是否可用由实际模型构造和集成验收负责。
- `validate_functional_model_assembly()` 要求 SceneAnalyzer、DecisionEngine 和至少一个 Detector 分别覆盖三个功能角色，且不能复用同一对象跨角色冒充。IR/SAR 两个 Detector 仍只是目标检测这一种功能，不能替代 DecisionEngine。
- `build_scene_description()` 新增独立 `SceneDescriptionResult`；`PipelineResult 保持不变`，现有调用方不需要增加必填字段。描述只消费结构化场景/质量结果并输出 `weather=unknown`，不读取文件名、目录或标签 metadata。

**兼容性：**Protocol 签名兼容，但行为约束更严格；修改元数据、返回非法 warning 或继续使用旧 registry 的实现会失败。

**负责人需要操作：**各岗位应检查 identity、warnings 是否为唯一且非空 snake_case 的 tuple，以及模型资源字段；不把私有 tensor 或 backend 缓冲传进 Pipeline。当前 `reference_v1` 的 reference 状态仍只代表接口联调基线，不代表正式模型精度或 Ascend 实测完成。

## 在线顺序

```text
ImageInput -> SceneAnalyzer -> QualityEstimator -> DecisionEngine
-> Preprocessor -> DetectorRouter -> DetectionRequest -> Detector
-> IncrementalSelector -> DeploymentTimingResult -> PipelineResult
```

在线 Pipeline 不调用 `IncrementalEvaluator`。它属于同学 5 的离线模型评估和晋级流程。

## 输入与输出

输入为 `ImageInput`，依赖 `Preprocessor`、`SceneAnalyzer`、`QualityEstimator`、`DecisionEngine`、`DetectorRouter`、`Detector` 与 `IncrementalSelector`。

主在线输出为 `PipelineResult`，其中必须包含：

```text
requested_detector_id
resolved_detector_id
fallback_used
fallback_reason
detections
incremental_selection
timing
```

`StrategyResult.fallback_used` 记录决策本身是否主动降为 `baseline`；`PipelineResult.fallback_used/fallback_reason` 只记录 Router 或 Detector 在请求之后发生的实际降级。因此 `UNKNOWN` 传感器可以出现“Strategy fallback=true、Pipeline fallback=false、requested=resolved=baseline”的合法组合。

所有业务模块从 `common.contracts` 导入稳定公共类型；`common.contracts_v1` 仅保留版本定义、Schema 与契约测试使用。

场景描述是独立派生输出：

```python
from pipeline import build_scene_description

description = build_scene_description(scene_result, quality_result)
```

该函数不把天气、遮挡或干扰猜成监督标签；当前 `weather=unknown`。IR 与 SAR 继续按单个
`ImageInput` 独立处理，不增加双图配对、同步融合或像素级融合接口。

## 最小调用

```python
from pipeline.controller import build_v1_demo_pipeline, load_v1_image_input
from common.serialization import dumps_json

item = load_v1_image_input("path/to/ir_air_example.png")
result = build_v1_demo_pipeline(class_count=4).run(item)
print(dumps_json(result, indent=2))
```

## 如何运行

```powershell
# 输出标准 Contracts v1 JSON；参考组件不代表正式模型指标。
python -m tools.run_pipeline_v1 --image "<IR 或 SAR 图像路径>" --class-count 4 --output-json artifacts\pipeline_result.json

# 先验证四个本地正式权重 SHA256，再执行 Scene -> Quality -> Decision -> Router -> Detector。
# --sensor 是可信传感器元数据，不使用文件名中的场景词作为场景模型输入。
python -m tools.run_formal_pipeline --image "<IR 或 SAR 图像路径>" --sensor IR --output-json artifacts\runs\formal_pipeline.json

# 仅 Scene/Decision 使用 ONNX Runtime；输出 timing.backend=cpu_hybrid_onnx_pytorch。
python -m tools.run_formal_pipeline --image "<IR 或 SAR 图像路径>" --sensor IR --runtime hybrid_onnx --output-json artifacts\runs\formal_pipeline_hybrid.json

# Scene、Decision、IR/SAR Detector 都使用 CPU ONNX Runtime；不是 OM/ACL/310B 实测。
python -m tools.run_formal_pipeline --image "<IR 或 SAR 图像路径>" --sensor IR --runtime onnx --output-json artifacts\runs\formal_pipeline_onnx.json

# 在冻结 test 上生成策略路由和实际检测的对比报告；不得据此再调训练参数或阈值。
python -m tools.evaluate_strategy_ablation --dataset artifacts\yolo_dataset --output artifacts\runs\strategy_ablation_v1\strategy_ablation.csv --metrics docs\metrics\strategy_ablation_v1.json

# 输出 V1 JSON 包装和检测可视化。
python -m tools.run_demo --image "<IR 或 SAR 图像路径>" --classes "<classes.txt 路径>" --output artifacts\demo_result.png
```

## 测试

```powershell
python -m pytest -q tests/test_pipeline_factory.py tests/test_formal_pipeline.py tests/test_formal_pipeline_cli.py tests/test_scene_description.py tests/test_pipeline_v1.py tests/test_pipeline_v1_cli.py tests/test_demo_pipeline.py tests/test_demo_cli.py
```

覆盖范围包括正常链路、Router fallback、Preprocessor 身份保持、SHA 防护、正式组件装配、显式 sensor 载入、真实图片参考工厂、标准 JSON 与两类 CLI。

## 后续接入要求

正式模型不要直接写入 `v1_controller.py`。统一使用 `pipeline.factory.PipelineComponents` 注册组件，权重和版本通过 `configs/model_registry.yaml` 登记；完整示例见 [正式模型接入指南](../docs/model_integration_guide.md)。`formal.py` 是当前已实现的本地装配入口，`controller.py` 中的 `build_v1_demo_pipeline()` 仍是无权重的接口联调基线。

- 同学 3 替换 `SceneAnalyzer`、`QualityEstimator`、`DecisionEngine`，不得改变 Pipeline 调用顺序。当前 `decision_v1` 已接入 formal Pipeline，但 `strategy_ablation_v1` 未显示检测收益，故不晋级且不在 test 上调参。
- 同学 4 替换 `Detector`，Router 只接收 `detector_id`，Detector 只接收 `DetectionRequest`。
- 同学 5 替换 `IncrementalSelector`；离线 `IncrementalEvaluator` 不进入单帧流程。
- 同学 6 提供真实 CPU/Ascend backend 计时与 benchmark，不得伪造设备指标。
- 任何 resize 必须将检测框恢复到原图 `xyxy_pixels`。
