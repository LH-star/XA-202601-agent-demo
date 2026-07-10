# 增量学习模块

负责人：同学 5。该模块负责小样本新类别学习和旧类别保持，不负责初始基础检测器训练。

## 模块职责

- 定义 base 和 incremental 阶段协议；
- 第一阶段实现 Replay；
- 第二阶段实现 Replay + Knowledge Distillation；
- 只有 KRR 不足时再评估 EWC；
- 计算旧类 mAP_before/mAP_after、KRR、新类 New-mAP 和更新时间；
- 管理候选模型，未达门槛时禁止覆盖稳定模型。

## 非职责

- 不修改原始数据或既有 split；
- 不训练最初的 `det_ir/det_sar`；
- 不实现 ONNX/Ascend backend；
- 不绕过门槛直接发布候选权重。

## 上下游关系

- 数据：同学 2 的 incremental manifest；
- 基础模型与评估：同学 4；
- 候选版本和结果：交给同学 1 模型注册及同学 6 部署验证；
- Pipeline 可将低置信度样本元数据加入缓冲，但人工确认标签后才能进入训练。

## 当前实现

`incremental/buffer.py` 只保存不确定样本的 `image_id` 和路径元数据，不复制受限图像，也不执行训练。它是联调用缓冲区，不等于完整增量学习算法。

## 当前调用

```python
from incremental.buffer import IncrementalBuffer

buffer = IncrementalBuffer(uncertainty_threshold=0.35)
selected = buffer.consider(image_input, pipeline_result)
print(selected, buffer.size)
```

## 目标输出 Mock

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

## 测试

当前缓冲区由 Pipeline 测试覆盖：

```powershell
python -m pytest -q tests/test_demo_pipeline.py tests/test_demo_cli.py
```

## 验收

- 每轮保存 base/candidate 模型版本和方法配置；
- 报告旧类 mAP_before、mAP_after、KRR 和新类 New-mAP；
- Replay 与 Replay+KD 分开消融；
- `promoted=false` 时稳定版本不变；
- 新数据没有随意创造未确认类别。

## 规划中的目标文件

```text
incremental/replay_buffer.py
incremental/train_incremental.py
incremental/distillation.py
incremental/eval_newmap_krr.py
incremental/model_registry.py
```
