# XA-202601 数据工程交接说明

本文档面向同学 1、3、4、5、6，说明“同学 2：多模态数据工程师”已经提供的数据输入、输出、manifest、Dataset 读取接口和各岗位使用方式。

## 1. 模块总体说明

数据工程模块负责把原始 IR/SAR 数据整理成可训练、可审计、可复现的数据资产。当前交付内容包括：

- 原始数据审计：检查图像、标签、类别和 bbox 合法性。
- 数据划分：仓库冻结 canonical split `base_split_v1`，所有成员生成相同 train/val/test。
- YOLO 格式数据集：供目标检测训练使用。
- 候选图像处理版本：raw、CLAHE、denoise、sharpen、denoise_light、denoise_medium、denoise_strong、SAR denoise。
- 场景识别 manifest：供场景识别模型读取。
- 增量学习 manifest：供增量学习模块按阶段读取。
- 公共 Dataset 读取代码：支持 detection 和 classification 两种模式。

本模块不修改原始数据，不假设 IR/SAR 配准，不做无依据的双模态同步增强。

### 成员首次初始化

Git 只分发代码、配置、`docs/base_split_manifest.csv` 和相对路径 manifest，不分发受限图像。每位成员拿到原始数据后运行：

```powershell
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
```

工具逐样本检查图片/标签 SHA256，严格生成 train/val/test=`540/104/106`，并拒绝缺图、多图、标签变化或 classes 不一致。普通成员不传 seed；只有同学 2 可以评审和更新 canonical split。

## 2. 输入是什么

原始数据目录：

```text
D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train
```

输入内容：

- `.png` 图像文件。
- 与图像同名的 `.txt` YOLO 标签文件。
- `classes.txt` 类别文件。

当前确认标签：

- `sensor_type`: `IR`, `SAR`
- `scene_label`: `air`, `sea`, `urban`, `forest`
- 目标类别：从 `classes.txt` 读取，不在脚本中重复手写。

## 3. 输出是什么

主要输出目录：

```text
artifacts/
docs/
```

核心输出：

- `artifacts/data_manifest.csv`: 原始数据逐样本审计清单。
- `docs/base_split_manifest.csv`: 不含本地路径的正式 split 身份与 SHA256 清单。
- `docs/label_check_report.md`: 数据审计报告。
- `artifacts/yolo_dataset`: raw YOLO 标准数据集。
- `artifacts/yolo_dataset_denoise`: denoise 候选数据集。
- `artifacts/yolo_dataset_sharpen`: sharpen 已验证候选数据集。
- `artifacts/yolo_dataset_denoise_light`: 轻量去噪候选数据集。
- `artifacts/yolo_dataset_denoise_medium`: 中等去噪候选数据集。
- `artifacts/yolo_dataset_denoise_strong`: 强去噪候选数据集。
- `artifacts/yolo_dataset_sar_denoise`: IR 保持 raw、SAR 去噪的数据集。
- `docs/scene_manifest.csv`: 场景识别清单。
- `docs/incremental_split_manifest.csv`: 增量学习清单。

## 4. 各 manifest 字段解释

详细字段定义见：

```text
docs/manifest_schema.md
```

简要说明：

- `data_manifest.csv`: 面向数据审计，记录原始图像、标签、尺寸、sha256、box 数量。
- `split_manifest.csv`: 面向检测训练，记录每张图属于 train/val/test 的哪个 split。
- `scene_manifest.csv`: 面向场景识别，记录 image、split、scene、sensor 和处理版本。
- `incremental_split_manifest.csv`: 面向增量学习，记录 image、label、split、stage、class_ids。

## 5. artifacts/yolo_dataset 给谁用

主要给同学 4 目标检测使用。

入口文件：

```text
artifacts/yolo_dataset/dataset.yaml
```

训练示例：

```powershell
yolo detect train data=artifacts/yolo_dataset/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_raw_10epoch
```

目的：使用 raw 数据建立检测主基准。

## 6. docs/scene_manifest.csv 给谁用

主要给同学 3 场景识别使用。

读取方式：

```python
from data_pipeline.dataset import MultiModalManifestDataset, pil_to_chw_float32

dataset = MultiModalManifestDataset(
    "docs/scene_manifest.csv",
    mode="classification",
    transform=pil_to_chw_float32,
)

sample = dataset[0]
image = sample["image"]
target = sample["target"]
scene_label = sample["scene_label"]
sensor_type = sample["sensor_type"]
```

目的：让场景识别模型直接读取图像和 `air/sea/urban/forest` 标签。

## 7. docs/incremental_split_manifest.csv 给谁用

主要给同学 5 增量学习模块使用。

读取方式：

```python
import csv

with open("docs/incremental_split_manifest.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

base_train = [row for row in rows if row["stage"] == "base_train"]
base_val = [row for row in rows if row["stage"] == "base_val"]
base_test = [row for row in rows if row["stage"] == "base_test"]
```

目的：在不创造新类别的前提下，先搭好 base 阶段训练、验证、测试接口。

## 8. data_pipeline/dataset.py 怎么调用

公共 Dataset：

```python
from data_pipeline.dataset import MultiModalManifestDataset, pil_to_chw_float32
```

检测模式：

```python
det_dataset = MultiModalManifestDataset(
    "artifacts/yolo_dataset/split_manifest.csv",
    mode="detection",
    transform=pil_to_chw_float32,
)

sample = det_dataset[0]
image = sample["image"]
labels = sample["labels"]
```

分类模式：

```python
cls_dataset = MultiModalManifestDataset(
    "docs/scene_manifest.csv",
    mode="classification",
    transform=pil_to_chw_float32,
)

sample = cls_dataset[0]
image = sample["image"]
target = sample["target"]
```

说明：默认返回 PIL Image；传入 `pil_to_chw_float32` 后返回 CHW、float32、范围 `[0, 1]` 的 NumPy 数组。

## 9. 不同岗位如何使用

### 同学 1：系统集成

使用 `docs/call_examples.md` 中的 pipeline 伪代码，把数据读取、预处理、场景模型、任务决策和检测器串起来。

### 同学 3：场景识别

使用：

```text
docs/scene_manifest.csv
data_pipeline/dataset.py
```

训练 scene classifier，并输出 scene、sensor、置信度等结果给同学 1。

### 同学 4：目标检测

使用：

```text
artifacts/yolo_dataset/dataset.yaml
artifacts/yolo_dataset_denoise_light/dataset.yaml
artifacts/yolo_dataset_sar_denoise/dataset.yaml
```

先以 raw 为主基准，再对 denoise 候选做对比实验。

### 同学 5：增量学习

使用：

```text
docs/incremental_split_manifest.csv
```

先读取 `base_train/base_val/base_test`，后续新增类别或新增轮次时再扩展 `stage`。

### 同学 6：部署

复用 `tools/make_processed_yolo_dataset.py` 中的预处理逻辑，并在部署端记录预处理耗时。当前不强制把任何增强作为默认部署预处理。
