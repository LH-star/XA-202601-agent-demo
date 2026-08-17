# 昇腾 310B 部署与工程化模块

ONNX/OM backend 放在对应 `SceneAnalyzer`、`DecisionEngine` 或 `Detector` 封装内部，并把私有输出适配成公共 Contract。逐帧耗时由 Pipeline 汇总为 `DeploymentTimingResult`，离线硬件测试返回 `DeploymentBenchmarkResult`；资源位置与边界见 [正式模型接入指南](../docs/model_integration_guide.md)。

## 负责人

同学 6，昇腾 310B 部署与工程化负责人；端侧 FPS 对应赛事 10 分性能指标。

## 模块职责

接收模型负责人交付的场景、任务决策、检测和增量候选 ONNX，完成模型检查、CPU 对照、ATC 转换、CANN/ACL 推理、端到端计时和板端工程打包。获得真实 310B 设备后再完成所有正式模型的 OM、量化、FPS/mAP 实测与演示视频；没有真实设备不得声明板端结果。

## 代码放置位置

`deployment/`；模型导出由同学 3、4、5 按各自模型负责，Pipeline 调用由同学 1 集成。

## 安装依赖

普通 CPU 环境在仓库根目录激活虚拟环境后执行：

```powershell
python -m pip install -r deployment/requirements.txt
```

该入口安装公共依赖、ONNX 和 ONNX Runtime，只覆盖模型检查与 CPU 对照。ATC、CANN 和 ACL 由目标 Ascend 环境单独安装，不能写入 pip requirements，也不能用 CPU 验证冒充 310B 实测。

任务领取、接口交付和验收命令统一见 [同学 6：部署与工程化交付卡](../docs/issue_backlog.md#同学-6部署与工程化交付卡)。任务状态只在 backlog 更新，本 README 只说明模块边界和使用方式。

## 当前状态

`partial`：

当前已完成 W1 ONNX 交付规范、ONNX 文件检查、ONNX Graph 验证、输入输出规格检查、SHA256 校验、Opset 检查、动态轴检查、ONNX Runtime CPU 推理验证、参考输出比较、CPU Benchmark 和报告生成；`OnnxSceneAnalyzer`、`OnnxDecisionEngine` 与 `OnnxYoloDetector` 已通过 `pipeline.formal` 的 `onnx` 入口真实接入。

当前实现支持在普通 CPU 环境下完成 ONNX 模型交付验收和性能参考，包括：

- ONNX 模型检查 CLI
- ONNX Runtime CPU backend
- Scene/Decision/Detector 的 typed CPU ONNX adapter 与全 ONNX Pipeline 装配
- CPU benchmark（warmup、平均耗时、P95、FPS）
- JSON/Markdown 报告生成

真实 Ascend 310B 环境相关的 ATC 转换、OM 推理、CANN/ACL backend、量化和板端 FPS/mAP 实测仍待设备到位后完成。

没有真实设备不得声明板端部署结果。

### 当前代码与实际作用

当前目录已实现：

- `check_onnx.py`
  - ONNX 模型检查主入口。
  - 支持模型文件检查、ONNX Graph 验证、输入输出规格检查、SHA256 校验、Opset 检查、动态轴检查等。
  - 支持 `--artifact-kind toy/formal` 区分开发测试和正式模型验收。

- `onnx_runtime_backend.py`
  - ONNX Runtime CPU 推理后端。
  - 用于 ONNX 模型加载、CPU 推理验证和参考输出比较。
  - `formal` 交付必须提供同一输入样本生成的 `reference_input.npy` 和 `reference_output.npy`；缺任一文件即失败，随机输入只用于 `toy` smoke。

- `benchmark.py`
  - CPU Benchmark 工具。
  - 支持 warmup、多轮测量、平均耗时、P95、FPS 和运行环境记录。

- `reporting.py`
  - 报告生成器。
  - 输出 JSON 和 Markdown 格式验证报告。

Contracts v1 已定义 `DeploymentTimingResult` 和 `DeploymentBenchmarkResult`，当前部署模块已完成 CPU/mock 验证闭环，可用于模型交付前检查和性能参考。

当前结论：部署模块已具备 ONNX 检查、CPU backend、benchmark 和全模型 CPU ONNX Pipeline 接入；IR/SAR Detector 的 ONNX 解码、host NMS、原图坐标恢复与 PT 对齐已完成。真实 Ascend 310B 环境下的 OM 转换、CANN/ACL 推理和板端性能结果仍待设备到位后完成。

## MVP/reference 边界

- 本目录当前包含 ONNX Runtime CPU backend、模型检查工具和 CPU benchmark，可用于模型交付前验收和 CPU 性能参考。
- Contracts 中的计时和 benchmark 结果类型属于正式公共基础，用于统一接口和结果格式，不代表真实设备部署成果。
- CPU/mock 测试只能验证接口、推理流程和统计口径，不能替代昇腾 310B 实测。
- 部署 backend 应封装在对应 `SceneAnalyzer`、`DecisionEngine` 或 `Detector` 适配器内部，不能把设备私有输出泄露给 Pipeline。
- `--artifact-kind toy` 用于开发和 CI 验证，`formal` 用于正式模型验收，toy 结果不得登记为正式模型结果。
- `hybrid_onnx` 明确表示 Scene/Decision 走 CPU ONNX Runtime、Detector 走 PyTorch；`onnx` 表示三类模型都走 CPU ONNX Runtime。二者都不是 OM、ACL 或 310B 成果。

**退役条件：**当前 CPU/mock reference 用于开发验证和 CI，不作为最终部署路径。未来若真实 Ascend backend 完成一致性测试、设备实测和模型资源登记，并且 Pipeline 不再依赖 mock 时，才能从默认运行路径移除；仍用于 CI 的 mock 应保留在测试夹具中。

### 负责人接下来要完成的事项

- 与同学 3/4/5 核对场景、决策、检测和增量候选模型的输入名、shape、dtype、opset 和输出结构，确保正式模型符合交付规范。
- 根据正式模型 spec 完成模型接入验证，确保 ONNX Runtime CPU 验证结果与模型方提供结果一致。
- 获得真实 Ascend/CANN 环境后实现正式模型的 ATC 转换、ACL 推理和 OM 部署。
- 完成真实设备上的量化、FPS/mAP 实测，并按照完整单帧链路输出端侧性能报告；没有设备时不得宣称板端部署完成。

## 模型预处理交接规范

统一示例见 [正式模型接入指南](../docs/model_integration_guide.md#模型预处理交接规范)，唯一字段模板以本目录的 [ONNX 模型交付规范](export_onnx_spec.md) 为准。同学 6 必须从模型 `config_path` 读取或等价实现已经登记的 `input / preprocess / postprocess`，不得在 ONNX/ACL 代码中另写一套字段名或未登记默认值。

部署验收必须使用同一组固定图片比较 PyTorch、ONNX Runtime 和 Ascend 输出。只有模型配置写 `postprocess.nms=host` 时才在模型外执行 NMS；图内或设备端已经执行 NMS 时不得重复执行。检测框始终按约定恢复到原图坐标，OM 原始输出不能被误认为最终 `DetectionResult`。

- 最终交付独立可运行工程、模型转换脚本、环境说明、硬件演示素材和端侧性能报告。

## 输入类型（v1）

在线计时关联 `frame_id`、`trace_id`、backend、model versions 与各阶段耗时；离线 benchmark 接收模型版本、warmup、测量次数和环境信息。

## 输出类型（v1）

`DeploymentTimingResult`（单帧）与 `DeploymentBenchmarkResult`（多轮）。

## 必须实现的 Protocol

当前 Contracts v1 未冻结 deployment 的 backend Protocol。模块实现应返回上述结果，任何新增 Protocol 必须先经同学 1 的契约评审。

## 最小实现模板

```python
from common.contracts import DeploymentTimingResult

def empty_timing(frame_id, trace_id):
    return DeploymentTimingResult(frame_id, trace_id, "cpu_mock", (), {}, 0.0)
```

```json
{"contract_version":"1.0","frame_id":"ir_air_000001","trace_id":"trace_001","backend":"cpu_mock","model_versions":[],"stage_times_ms":{},"total_time_ms":0.0,"warnings":[]}
```

## 如何单独运行

当前已提供 ONNX 检查 CLI，可在普通 CPU 环境下独立运行模型检查和 CPU 验证流程。

### 检查 ONNX 模型

```bash
python -m deployment.check_onnx \
    --model path/to/model.onnx \
    --spec path/to/model_spec.yaml \
    --artifact-kind toy \
    --report artifacts/models/deployment/model_id/onnx_check_report.json
```
参数说明

|参数	|说明|
| --- | --- |
|--model	| ONNX 模型文件路径|
|--spec | model_spec.yaml 文件路径|
|--artifact-kind	| toy（开发/CI）或 formal（正式模型验收）|
|--report | JSON 报告输出路径，同时生成 Markdown 报告|

退出码
0：所有必检项通过
1：存在必检项失败

当前 CLI 支持 ONNX 文件检查、Graph 验证、输入输出规格检查、SHA256 校验、Opset 检查、动态轴检查等功能。

真实 Ascend 310B 的 ATC 转换、OM 推理和 ACL 后端运行需在设备环境到位后接入。

## 测试

正式实现必须新增 ONNX schema、CPU 结果一致性、耗时单位/有限值和 benchmark 统计测试；没有设备时只测试 CPU/mock，不宣称 Ascend 通过。

当前已实现部署专项测试：

- ONNX backend 加载与推理验证
- CPU 结果一致性检查
- benchmark 统计结果检查
- 耗时单位和有限值检查

运行：

```bash
pytest -q tests/test_deployment_backend.py tests/test_deployment_benchmark.py
```

## 禁止事项

- 不训练模型、不修改数据/标签/split，也不改变业务决策。
- 不把真实权重、ONNX、OM、设备日志、缓存或私有路径提交 Git。
- 不将多轮 benchmark 字段混入单帧 TimingResult。
- 不在没有实机、CANN 与环境记录时发布板端 FPS。

## PR 验收标准

- 输出遵从 v1 类型，阶段耗时单位为 ms 且总耗时口径明确；
- ONNX 输入输出名称、shape、dtype、opset 与模型方共同记录；
- benchmark 记录设备/软件环境、warmup、次数、平均/P95/FPS 或说明缺失；
- 测试与 README 明确区分 CPU/mock 和真实设备结果。
