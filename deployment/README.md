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

`completed`：已完成 ONNX 检查与 CPU/ONNX Runtime 验证 MVP。

当前已实现：

- ONNX 模型文件检查
- model_spec.yaml 输入输出规范校验
- ONNX Runtime CPU backend
- CPU 推理验证
- 输出有限值检查
- SHA256 校验接口
- benchmark 统计
- JSON 报告生成
- pytest 自动化测试

当前代码：

- `check_onnx.py`：ONNX 模型检查 CLI
- `onnx_runtime_backend.py`：ONNX Runtime CPU backend
- `benchmark.py`：CPU benchmark 工具
- `reporting.py`：结果报告生成

当前实现仅验证 CPU 环境下 ONNX 模型的正确性和性能统计。

不代表：

- Ascend 310B 部署完成
- CANN/ACL 推理完成
- OM 模型生成完成
- 板端 FPS 实测完成

真实设备结果需要在获得 Ascend 环境后单独验收。

## MVP/reference 边界

- 本目录已完成 ONNX Runtime CPU reference MVP，当前没有 OM 推理代码和真实 Ascend 310B benchmark。
- Contracts 中的计时和 benchmark 结果类型属于正式公共基础，不是部署成果。
- CPU/mock 测试只能验证接口和统计口径，不能替代昇腾 310B 实测。
- 部署 backend 应封装在对应 SceneAnalyzer、DecisionEngine 或 Detector 适配器内部，不能把设备私有输出泄露给 Pipeline。

**退役条件：**当前没有可退役的部署 MVP。未来若增加 CPU/mock reference，只有真实后端完成一致性测试、设备实测和模型资源登记，并且 Pipeline 不再依赖 mock 时，才能从默认运行路径移除；仍用于 CI 的 mock 应留在测试夹具中。

### 负责人接下来要完成的事项

- 先实现 ONNX 输入输出检查和 CPU/ONNX Runtime backend，建立可在普通电脑验证的最小闭环。
- 实现单帧阶段计时与多轮 benchmark，明确 warmup、测量次数、平均/P95/FPS 口径。
- 与同学 3/4/5 核对场景、决策、检测和增量候选模型的输入名、shape、dtype、opset 和输出结构。
- 获得真实 Ascend/CANN 环境后实现全部正式模型的 ATC/ACL，并按完整单帧链路报告实测结果；没有设备时不得宣称板端部署完成。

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

CPU 环境下可以运行：

```bash
python -m deployment.check_onnx \
  --model <model.onnx> \
  --spec <model_spec.yaml> \
  --report artifacts/models/deployment/<model_id>/onnx_check.json
```
成功退出码为 0。

该命令仅验证 ONNX Runtime CPU 环境，不代表 Ascend 310B 部署结果。

## 测试

正式实现必须新增 ONNX schema、CPU 结果一致性、耗时单位/有限值和 benchmark 统计测试；没有设备时只测试 CPU/mock，不宣称 Ascend 通过。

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
