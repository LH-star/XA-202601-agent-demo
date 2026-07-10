# 数据工程模块

负责人：同学 2。公共契约见 [docs/module_contracts.md](../docs/module_contracts.md)，协作规则见 [docs/team_collaboration.md](../docs/team_collaboration.md)。

## 模块职责

- 只读审计原始 IR/SAR 图像、YOLO 标签和 `classes.txt`；
- 校验坏图、缺失/孤立/空标签、类别和 bbox；
- 生成 SHA256、尺寸、传感器、场景和标注数量清单；
- 固定 seed 完成防泄漏 train/val/test 划分；
- 生成标准 YOLO Dataset、dataset.yaml 和 split manifest；
- 生成 IR/SAR 独立候选处理版本；
- 提供 detection/classification 公共 Dataset；
- 为场景识别和增量学习生成 manifest。

## 非职责

- 不训练场景、检测或增量模型；
- 不选择最终模型；
- 不修改原始数据；
- 不假设 IR/SAR 空间配准；
- 不做没有配对证据的同步增强；
- 不创建天气、遮挡或干扰监督标签。

## 上下游关系

- 输入：原始图像、同名 YOLO `.txt`、`classes.txt`；
- 输出给同学 3：`docs/scene_manifest.csv` 和 classification Dataset；
- 输出给同学 4：`artifacts/yolo_dataset/dataset.yaml`；
- 输出给同学 5：`docs/incremental_split_manifest.csv`；
- 输出给同学 1：manifest、Dataset 和处理版本信息；
- 本模块不调用其他模型模块。

## 当前实现

```text
data_pipeline/dataset.py
data_pipeline/augmentation_ir.py
data_pipeline/augmentation_sar.py
tools/audit_dataset.py
tools/prepare_yolo_dataset.py
tools/make_processed_yolo_dataset.py
tools/build_scene_manifest.py
tools/build_incremental_manifest.py
```

## 运行命令

在仓库根目录执行：

```powershell
python -m tools.audit_dataset "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train"

python -m tools.prepare_yolo_dataset `
  --source "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train" `
  --output artifacts\yolo_dataset `
  --seed 20260705 `
  --group-span 10

python -m tools.make_processed_yolo_dataset `
  --input artifacts\yolo_dataset `
  --output artifacts\yolo_dataset_sar_denoise `
  --ir-mode raw `
  --sar-mode denoise

python -m tools.build_scene_manifest `
  --input artifacts\yolo_dataset `
  --output docs\scene_manifest.csv `
  --process-version raw

python -m tools.build_incremental_manifest `
  --input artifacts\yolo_dataset `
  --output docs\incremental_split_manifest.csv
```

## Dataset 调用

```python
from data_pipeline.dataset import MultiModalManifestDataset, pil_to_chw_float32

dataset = MultiModalManifestDataset(
    "docs/scene_manifest.csv",
    mode="classification",
    transform=pil_to_chw_float32,
)
sample = dataset[0]
```

`pil_to_chw_float32` 返回 CHW、`float32`、范围 `[0,1]` 的 NumPy 数组。默认不传 transform 时返回 RGB PIL Image。

## Mock 输出

```json
{
  "image_path": "artifacts/yolo_dataset/images/test/ir_r1_base_air_000010.png",
  "split": "test",
  "scene_label": "air",
  "sensor_type": "IR",
  "process_version": "raw"
}
```

## 验收

```powershell
python -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_engineering_manifests.py
```

验收结果必须证明：原始数据未改动、manifest 可追溯、split 无交叉、图像与标签 stem 一致、处理版本没有修改标签。

## 规划中的补充项

- `excluded_samples.csv`：低质量样本及原因；
- 图像模式/通道统计；
- 增强输出目录的严格覆盖保护；
- 离线处理与在线预处理复用同一实现。
