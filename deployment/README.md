# 部署与性能测试模块

负责人：同学 6。当前目录是接口规划，仓库尚未实现完整部署代码。

## 模块职责

- 制定 Scene/Detection ONNX 输入输出规范；
- 使用 ONNX Runtime 验证输出一致性；
- 提供 CPU backend，供完整 Pipeline 联调和计时；
- 提供 ATC 转换模板和 AscendCL backend 接口；
- 拿到 310B/CANN 后执行 ONNX→OM、ACL 推理和可选 INT8；
- 统计读取、预处理、场景、决策、检测和后处理完整耗时；
- 报告 P50/P95、吞吐和端到端 FPS。

## 非职责

- 不训练模型；
- 不修改数据和标签；
- 不改变任务决策；
- 没有真实设备时不报告 310B FPS 或宣称部署完成。

## 上下游关系

- 输入：同学 3/4 导出的 ONNX、输入输出规范和模型版本；
- 被同学 1 Pipeline 通过统一 backend 接口调用；
- 输出：CPU/Ascend backend、OM（有设备时）、计时结果和部署报告；
- 发现不支持算子或输出差异时反馈模型导出负责人，不私自修改模型结构。

## 目标调用方式

以下是本模块需要实现后的验收入口，当前尚不可运行：

```powershell
python deployment/check_onnx.py --model artifacts/models/det_ir.onnx
python deployment/benchmark.py --config configs/deploy.yaml --backend cpu
```

获得 CANN 环境后：

```bash
bash deployment/atc_convert_template.sh artifacts/models/det_ir.onnx
python deployment/benchmark.py --config configs/deploy.yaml --backend ascend
```

## Mock 输出

```json
{
  "frame_id": "ir_r1_base_air_000010",
  "backend": "cpu_onnxruntime",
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

## 验收

- ONNX 能加载且输入输出名、shape、dtype 与规范一致；
- PyTorch/ONNX 同输入结果差异有量化记录；
- CPU backend 可被 Pipeline 替换调用；
- 计时包含完整链路并说明 warmup、样本数和 batch；
- 真实设备结果必须记录 CANN、固件、设备型号和模型摘要。

## 规划中的目标文件

```text
deployment/export_onnx_spec.md
deployment/check_onnx.py
deployment/atc_convert_template.sh
deployment/cpu_backend.py
deployment/ascend_backend.py
deployment/timer.py
deployment/benchmark.py
deployment/deploy_report.md
```
