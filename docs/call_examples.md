# 数据工程调用示例

本文档给出四类最小调用示例，其他同学复制后只需要按本机路径修改少量参数即可使用。

## 0. 所有岗位首次初始化

Git pull 不分发受限数据。拿到原始 750 样本后先运行，成功输出 `base_split_v1` 与 540/104/106 后再执行后续示例：

```powershell
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
```

## A. 同学 4：目标检测训练

### A1. raw 主基准

```powershell
yolo detect train data=artifacts/yolo_dataset/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_raw_10epoch
```

目的：使用未经增强覆盖的 raw 数据建立检测主基准，后续所有增强版本都与它对比。

### A2. denoise_light 候选

```powershell
yolo detect train data=artifacts/yolo_dataset_denoise_light/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_denoise_light_10epoch
```

目的：评估轻量去噪是否提升 Recall、mAP50 或 mAP50-95。

### A3. SAR denoise 分模态候选

```powershell
yolo detect train data=artifacts/yolo_dataset_sar_denoise/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_sar_denoise_10epoch
```

目的：只对 SAR 图像去噪，避免把 IR 和 SAR 混为同一种图像分布处理。

## B. 同学 3：场景识别读取

```python
from data_pipeline.dataset import MultiModalManifestDataset, pil_to_chw_float32

dataset = MultiModalManifestDataset(
    "docs/scene_manifest.csv",
    mode="classification",
    transform=pil_to_chw_float32,
)

sample = dataset[0]
image = sample["image"]          # np.ndarray, shape=(3, H, W), float32, [0, 1]
target = sample["target"]        # air/sea/urban/forest 对应的类别索引
scene = sample["scene_label"]    # 原始场景标签字符串
sensor = sample["sensor_type"]   # IR 或 SAR
split = sample["split"]          # train/val/test

print(image.shape, target, scene, sensor, split)
```

目的：用统一 Dataset 读取场景识别数据，避免每个模型重复解析文件名。

## C. 同学 5：增量学习读取

```python
import csv
from collections import defaultdict

manifest_path = "docs/incremental_split_manifest.csv"

by_stage = defaultdict(list)
with open(manifest_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        by_stage[row["stage"]].append(row)

base_train = by_stage["base_train"]
base_val = by_stage["base_val"]
base_test = by_stage["base_test"]

print(len(base_train), len(base_val), len(base_test))
print(base_train[0]["image_path"], base_train[0]["class_ids"])
```

目的：先基于已有 split 搭好增量学习的 base 阶段接口，后续再扩展 `incremental_round_1` 等阶段。

## D. 同学 1：完整 pipeline 最小调用

```python
from common.contracts import PipelineResult
from pipeline.controller import build_v1_demo_pipeline, load_v1_image_input

item = load_v1_image_input(r"D:\path\to\one_ir_or_sar_image.png")
pipeline = build_v1_demo_pipeline(class_count=4)
result: PipelineResult = pipeline.run(item, trace_id="local-example")

print(result.scene.scene_label.value)
print(result.requested_detector_id, result.resolved_detector_id)
print(result.detections.boxes)
print(result.warnings)
```

这段代码使用仓库当前的 Contracts v1 公共 API，可以在把路径替换为一张真实 IR/SAR 图片后运行。当前装配是用于接口联调的**参考基线**，不代表已训练模型精度、检测 mAP、增量效果或真实 Ascend 部署结论。

## E. 生成候选数据集命令

严格生成规则：processed 输出目录必须不存在或为空，并且不得与源数据集重叠（包括互为父子目录）。工具不会覆盖非空目标。raw 物化使用 `copy + verify` 并禁止 hardlink；空 label 文件合法，missing / malformed label 会失败。CLAHE 必须安装 OpenCV，无静默 fallback。`docs/base_split_manifest.csv` 以及可移植下游 `split_manifest.csv`、`scene_manifest.csv`、`incremental_split_manifest.csv` 使用相对路径；audit 遇到 unknown sensor/scene 会记录 fatal 问题。

例外是 `artifacts/data_manifest.csv`：它是本地只读审计产物，为核对受限数据身份而保留受限原始数据绝对路径，不得提交或共享，不属于可移植下游 manifest。

```powershell
python tools/make_processed_yolo_dataset.py --input artifacts/yolo_dataset --output artifacts/yolo_dataset_denoise_light --mode denoise_light
```

目的：生成轻量去噪版本，用于检测对比实验。

```powershell
python tools/make_processed_yolo_dataset.py --input artifacts/yolo_dataset --output artifacts/yolo_dataset_denoise_medium --mode denoise_medium
```

目的：生成中等去噪版本，观察去噪强度增加后是否影响小目标边缘。

```powershell
python tools/make_processed_yolo_dataset.py --input artifacts/yolo_dataset --output artifacts/yolo_dataset_denoise_strong --mode denoise_strong
```

目的：生成强去噪版本，验证过强平滑是否损失检测细节。

```powershell
python tools/make_processed_yolo_dataset.py --input artifacts/yolo_dataset --output artifacts/yolo_dataset_sar_denoise --ir-mode raw --sar-mode denoise
```

目的：IR 保持 raw，仅对 SAR 去噪，验证分模态处理是否优于全局处理。
