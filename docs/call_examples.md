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

## D. 同学 1：完整 pipeline 最小伪代码

```python
from pathlib import Path

from PIL import Image

from data_pipeline.dataset import pil_to_chw_float32


def preprocess_image(image_path: str, process_mode: str = "raw"):
    image = Image.open(image_path).convert("RGB")
    # 当前系统集成默认 raw；如果要启用候选预处理，应读取对应 artifacts 数据集或复用处理函数。
    return pil_to_chw_float32(image)


def run_pipeline(image_path: str, scene_model, decision_model, detector):
    image_tensor = preprocess_image(image_path, process_mode="raw")

    scene_result = scene_model.predict(image_tensor)
    # scene_result 示例: {"scene_label": "sea", "sensor_type": "SAR", "confidence": 0.91}

    decision = decision_model.select_strategy(scene_result)
    # decision 示例: {"detector_profile": "yolo_raw", "threshold": 0.25}

    detections = detector.predict(
        image_path=image_path,
        threshold=decision["threshold"],
    )

    return {
        "image_path": str(Path(image_path)),
        "scene": scene_result,
        "decision": decision,
        "detections": detections,
    }
```

目的：说明数据工程接口如何进入系统集成链路。数据工程只负责读取和预处理接口，不替代场景模型、决策模型或检测器实现。

## E. 生成候选数据集命令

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
