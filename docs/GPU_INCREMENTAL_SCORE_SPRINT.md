# R2 增量模型冲分 GPU 操作单

> 2026-09-14 独立验证门禁已补齐：训练实现保留 R2 全部合法标注并接入旧类输出蒸馏，正式配置按模态、场景和标签组合固定划分 80% 训练集与 20% 验证集。上一轮 5 epoch 回包只证明 PR91 损失路径可运行；必须用本页新配置重新短训，才能形成候选比较依据。

本操作单只用于提升 `New-mAP50` 与 KRR 的候选选择。它不替代正式官方评测，也不能使用 R1 基础图片或标签参加训练、早停、阈值选择或候选排序。

## 边界

- 唯一训练和验证来源：组委会发放的 `datasets_r2_inc_train`。
- 固定类别：0-3 为旧类，4 `patrol_boat`、5 `armored_vehicle` 为本轮新增类。
- 可加载上一阶段基础模型作为初始化和教师模型；教师只对 R2 图片产生预测。
- 任何 R1/base/test 图像、标签、mAP 或调参记录都不得写入候选排名输入。
- 固定验证策略：`stratified_holdout_v1`、`fraction=0.2`、`seed=20260705`；训练与验证清单必须独立且哈希不同。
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

当前短程门禁不要直接修改仓库中的正式 YAML。分别复制 IR/SAR 配置为本机临时文件，只改两项：`training.epochs: 5`，以及新的 `output.dir`（例如 `artifacts/models/incremental/independent_val_short_v1/ir` 和 `.../sar`）。其他字段、seed、验证策略、数据路径、基础权重和蒸馏权重保持不变。不得复用上一轮输出目录或其 `incremental_data.yaml`。短程输出用于确认新旧类在独立 R2 验证集上均有有效 AP；任一模态仍为零就停止，不启动 50 epoch 矩阵。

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

1. 六类 checkpoint 及其 SHA256；候选选择后才导出 ONNX，并记录其 SHA256。
2. `training_metadata.json`：seed、R2 数据版本、R2 validation split、训练时长、KD/LwF 配置、基础/教师模型 SHA256、三段预处理模式。
3. R2 validation 指标 JSON：`new_class_map50`、`old_class_proxy_map50`、`teacher_drift`、`update_latency_ms`；不得包含 R1/base/test 指标。
4. 新类别输出饱和检查：有限数目的 R2 图像、有限且非零预测、无 NaN/越界框。
5. GPU 环境（Python、Torch、Ultralytics、CUDA、GPU 名称）和交接包 SHA256。

`training_metadata.json.validation_split` 必须包含固定策略、训练/验证样本数、两侧类别集合及两个清单 SHA256。交接工具会拒绝字段缺失、策略被修改、类别覆盖不一致或两个清单哈希相同的候选。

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

选择规则固定为：新类 R2 validation mAP50 最高；差距不超过 `0.005` 时旧类代理 mAP50 更高者优先；再依次比较较小 teacher drift、较短更新时延和候选 ID。工具拒绝 `test`、`base_test`、R1/base 数据版本，以及在正式输出口径下饱和的候选。结果仍是 `selected_pending_official_metrics`；只有官方三个预测集经过组织方程序计算后，才可声明 New-mAP50/KRR。

## C0 完成后的候选审计

50 epoch C0 回传后，不要重新训练、不要导出 ONNX，也不要覆盖板端 OM。先在 GPU 电脑更新到含审计工具的 `develop`，对 C0 与登记的四类基础模型在同一份 R2 验证清单上做一次只推理审计。mAP50 仍由 Ultralytics 的低阈值评估计算；候选资格的饱和门禁固定使用正式输出口径 `conf=0.25`、`IoU=0.45`、`max_det=300`。`conf=0.001`、`IoU=0.7` 的全量扫描只作为输出密度诊断写入报告，不参与拒绝候选；不会读取 R1/base/test 图像或标签。

```powershell
$Repo = "E:\XA-202601-agent-demo"
$Work = "E:\gpu_independent_val_20260914_144522_b89a915d"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
$Run = Join-Path $Work "artifacts\independent_val_c0_50_v1"

Set-Location $Repo
git pull --ff-only origin develop

& $Py -m tools.audit_incremental_candidate `
  --candidate-id ir_c0_50 `
  --sensor IR `
  --candidate "$Run\ir\candidate_round_1.pt" `
  --teacher "$Repo\artifacts\models\detection_candidates\det_ir_raw_e100_candidate\model.pt" `
  --data "$Run\ir\incremental_data.yaml" `
  --metadata "$Run\ir\training_metadata.json" `
  --saturation-confidence 0.25 `
  --saturation-iou 0.45 `
  --diagnostic-confidence 0.001 `
  --diagnostic-iou 0.7 `
  --output "$Run\ir_audit.json"

& $Py -m tools.audit_incremental_candidate `
  --candidate-id sar_c0_50 `
  --sensor SAR `
  --candidate "$Run\sar\candidate_round_1.pt" `
  --teacher "$Repo\artifacts\models\detection_candidates\det_sar_denoise_light_e50_candidate\model.pt" `
  --data "$Run\sar\incremental_data.yaml" `
  --metadata "$Run\sar\training_metadata.json" `
  --saturation-confidence 0.25 `
  --saturation-iou 0.45 `
  --diagnostic-confidence 0.001 `
  --diagnostic-iou 0.7 `
  --output "$Run\sar_audit.json"
```

成功后合成选择器输入；`selected_pending_official_metrics` 仅表示内部 R2 候选选择完成，不代表官方 New-mAP50 或 KRR 已达标：

```powershell
$env:XA_C0_RUN = $Run
@'
from pathlib import Path
import json
import os

root = Path(os.environ["XA_C0_RUN"])
reports = [json.loads((root / name).read_text(encoding="utf-8")) for name in ("ir_audit.json", "sar_audit.json")]
assert all(item["audit_scope"]["official_test_used"] is False for item in reports)
(root / "c0_50_metrics.json").write_text(
    json.dumps({"candidates": [item["selection_metric"] for item in reports]}, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
'@ | & $Py -

& $Py -m tools.select_incremental_candidate `
  --config incremental\configs\round_1_candidate_selection.yaml `
  --metrics "$Run\c0_50_metrics.json" `
  --output "$Run\c0_50_selection.json"
```

回传 `ir_audit.json`、`sar_audit.json`、`c0_50_metrics.json` 与 `c0_50_selection.json`。只有负责人确认候选后，才安排 ONNX/OM 与板端完整 FPS 验收。
