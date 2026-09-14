# R2 增量模型冲分 GPU 操作单

> 2026-09-14 有限解禁：训练实现已经保留 R2 全部合法标注，并接入旧类输出蒸馏。新的权重仍未通过 R2 validation，因此暂不执行 C0/C1/C2 完整矩阵；先各运行一个 IR/SAR 短程候选，确认旧类 AP 不再为零且新类 AP 有效，再决定是否恢复本页矩阵。

本操作单只用于提升 `New-mAP50` 与 KRR 的候选选择。它不替代正式官方评测，也不能使用 R1 基础图片或标签参加训练、早停、阈值选择或候选排序。

## 边界

- 唯一训练和验证来源：组委会发放的 `datasets_r2_inc_train`。
- 固定类别：0-3 为旧类，4 `patrol_boat`、5 `armored_vehicle` 为本轮新增类。
- 可加载上一阶段基础模型作为初始化和教师模型；教师只对 R2 图片产生预测。
- 任何 R1/base/test 图像、标签、mAP 或调参记录都不得写入候选排名输入。
- 每个模态最多跑 C0、C1、C2 三个候选，避免在官方测试前无限搜索。

## 候选矩阵

| ID | 方法 | 固定内容 | 目的 |
| --- | --- | --- | --- |
| C0 | KD/LwF 基线 | 当前 50 epoch、`distillation_weight=0.5` | 可复现基线 |
| C1 | 强保持 | 同一数据、seed 和 epoch，提高蒸馏权重 | 降低旧类遗忘 |
| C2 | 弱蒸馏 | 同一数据、seed 和 epoch，降低蒸馏权重 | 提升新类适应 |

除该矩阵外不得新增候选；若 C0/C1/C2 都无法通过输出饱和门禁，应停止并记录故障，而不是继续试错。候选选择现还要求新类和旧类 R2 validation AP 均大于零；某模态没有合格候选则停止选择（退出码 2）。正 AP 不是官方 KRR 达标证明。

固定参数：C0 使用 `distillation_weight=0.5`，C1 使用 `0.8`，C2 使用 `0.25`；其他训练字段保持与 `official_round_1_ir.yaml` / `official_round_1_sar.yaml` 一致。当前训练入口没有经过验收的“局部解冻”参数，因此不得自行添加该类配置。

## GPU 执行

在 GPU 电脑仓库根目录运行。先确认训练环境和 R2 数据只读准备：

```powershell
& ".\.venv\Scripts\python.exe" -m tools.check_training_environment --require-cuda
& ".\.venv\Scripts\python.exe" -m tools.prepare_incremental_round `
  --source "D:\path\to\datasets_r2_inc_train" `
  --output artifacts\incremental_round_1_full_labels
```

当前短程门禁不要直接修改仓库中的正式 YAML。分别复制 IR/SAR 配置为本机临时文件，只改两项：`training.epochs: 5`，以及新的 `output.dir`（例如 `artifacts/models/incremental/retention_short_v1/ir` 和 `.../sar`）。其他字段、seed、数据路径、基础权重和蒸馏权重保持不变。短程输出只用于检查旧类与新类是否同时具有正 AP，不得晋级、上板或登记为正式模型；任一模态仍为零就停止，不启动 50 epoch 矩阵。

短程门禁通过后，恢复完整矩阵时，以 IR 为例复制 `incremental/configs/official_round_1_ir.yaml` 为本机候选配置，仅修改候选 ID、KD 权重；基础权重仍必须是登记的优化 IR 基座。SAR 使用 SAR 配置和优化 SAR 基座。每次训练前先运行：

```powershell
& ".\.venv\Scripts\python.exe" -m incremental.train_incremental `
  --config incremental\configs\official_round_1_ir.yaml `
  --base-checkpoint artifacts\models\detection_candidates\det_ir_raw_e100_candidate\model.pt `
  --registry configs\model_registry.yaml `
  --dry-run
```

训练输出必须位于独立目录，例如 `artifacts/models/incremental/round_1_score_sprint/ir_c0/`，不能覆盖现有候选或基础模型。

## 必须回传的证据

每个 IR/SAR 候选须提交下列文件，再由负责人比较：

1. 六类 checkpoint、ONNX 文件及各自 SHA256。
2. `training_metadata.json`：seed、R2 数据版本、R2 validation split、训练时长、KD/LwF 配置、基础/教师模型 SHA256、三段预处理模式。
3. R2 validation 指标 JSON：`new_class_map50`、`old_class_proxy_map50`、`teacher_drift`、`update_latency_ms`；不得包含 R1/base/test 指标。
4. 新类别输出饱和检查：有限数目的 R2 图像、有限且非零预测、无 NaN/越界框。
5. GPU 环境（Python、Torch、Ultralytics、CUDA、GPU 名称）和交接包 SHA256。

将所有候选的验证指标合并为下列 JSON，字段必须完整：

```json
{
  "candidates": [
    {
      "candidate_id": "ir_c0",
      "sensor_type": "IR",
      "data_version": "datasets_r2_inc_train",
      "selection_stage": "incremental_round_1",
      "selection_split": "val",
      "new_class_map50": 0.0,
      "old_class_proxy_map50": 0.0,
      "teacher_drift": 0.0,
      "update_latency_ms": 0.0,
      "saturation_passed": true
    }
  ]
}
```

## 统一选择

负责人在主机运行：

```powershell
& ".\.venv\Scripts\python.exe" -m tools.select_incremental_candidate `
  --config incremental\configs\round_1_candidate_selection.yaml `
  --metrics artifacts\experiments\incremental_round_1_gpu_metrics.json `
  --output artifacts\experiments\incremental_round_1_selection.json
```

选择规则固定为：新类 R2 validation mAP50 最高；差距不超过 `0.005` 时旧类代理 mAP50 更高者优先；再依次比较较小 teacher drift、较短更新时延和候选 ID。工具拒绝 `test`、`base_test`、R1/base 数据版本以及饱和候选。结果仍是 `selected_pending_official_metrics`；只有官方三个预测集经过组织方程序计算后，才可声明 New-mAP50/KRR。
