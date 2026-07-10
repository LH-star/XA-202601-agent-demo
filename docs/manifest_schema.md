# Manifest 字段说明

本文档说明 XA-202601 数据工程模块生成的 manifest 文件结构，便于其他岗位稳定读取。

## 1. artifacts/data_manifest.csv

用途：原始数据审计清单。每一行对应一张原始图像。

| 字段 | 含义 |
| --- | --- |
| `image_path` | 原始图像绝对路径。 |
| `label_path` | 原始 YOLO 标签绝对路径；缺失时为空。 |
| `filename` | 图像文件名。 |
| `sensor_type` | 传感器类型，当前为 `IR` 或 `SAR`。 |
| `scene_label` | 场景标签，当前为 `air/sea/urban/forest`。 |
| `width` | 图像宽度。 |
| `height` | 图像高度。 |
| `sha256` | 图像文件 SHA256，用于重复性和篡改检查。 |
| `has_label` | 是否存在同名标签文件。 |
| `num_boxes` | 标签中的有效 bbox 数量。 |

## 2. artifacts/yolo_dataset/split_manifest.csv

用途：YOLO 数据划分清单。每一行对应一张已经 materialize 到 YOLO 目录的图像。

| 字段 | 含义 |
| --- | --- |
| `image_path` | YOLO 数据集中的图像路径。 |
| `label_path` | YOLO 数据集中的标签路径。 |
| `filename` | 图像文件名。 |
| `split` | 数据划分，取值为 `train/val/test`。 |
| `sensor_type` | 传感器类型，当前为 `IR` 或 `SAR`。 |
| `scene_label` | 场景标签，当前为 `air/sea/urban/forest`。 |
| `group` | 按文件编号和 `group-span` 计算出的分组编号，用于减少相邻样本泄漏。 |
| `image_sha256` | 源图像 SHA256。 |
| `label_sha256` | 源标签 SHA256。 |

## 3. docs/scene_manifest.csv

用途：场景识别数据清单，给同学 3 使用。

| 字段 | 含义 |
| --- | --- |
| `image_path` | 图像路径。 |
| `split` | 数据划分，取值为 `train/val/test`。 |
| `scene_label` | 场景标签，当前为 `air/sea/urban/forest`。 |
| `sensor_type` | 传感器类型，当前为 `IR` 或 `SAR`。 |
| `process_version` | 图像处理版本，例如 `raw`、`denoise`、`sar_denoise`。 |

注意：`scene_label` 来自文件名或 manifest 中已经确认的信息，不包含天气、遮挡、干扰等弱标签。

## 4. docs/incremental_split_manifest.csv

用途：增量学习数据清单，给同学 5 使用。

| 字段 | 含义 |
| --- | --- |
| `image_path` | 图像路径。 |
| `label_path` | YOLO 标签路径。 |
| `split` | 数据划分，取值为 `train/val/test`。 |
| `stage` | 增量阶段，当前为 `base_train/base_val/base_test`。 |
| `class_ids` | 该图像中出现的类别 ID，多个类别用 `|` 分隔。 |
| `sensor_type` | 传感器类型，当前为 `IR` 或 `SAR`。 |
| `scene_label` | 场景标签，当前为 `air/sea/urban/forest`。 |

当前版本不随意创造新类别。后续如果比赛要求增量轮次，可追加 `incremental_round_1` 等 stage。
