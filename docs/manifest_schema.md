# Manifest 字段说明

本文档说明 XA-202601 数据工程模块生成的 manifest 文件结构，便于其他岗位稳定读取。

路径规则：Git 跟踪的 manifest 统一使用相对路径，解析基准是**相对于 manifest 文件所在目录**。`MultiModalManifestDataset` 自动按该规则解析，同时兼容历史绝对路径。Git pull 不包含 `artifacts/` 中的受限图片，成员必须先运行 `tools.bootstrap_local_data`。

## 严格校验与路径语义

Git 跟踪的 `docs/base_split_manifest.csv` 以及可移植下游 `split_manifest.csv`、`scene_manifest.csv`、`incremental_split_manifest.csv` 必须写相对路径，并相对于各自 manifest 文件所在目录解析。`artifacts/data_manifest.csv` 是本地只读审计产物，为核对受限数据身份而保留受限原始数据绝对路径；它不得提交或共享，不属于可移植下游 manifest。已存在的空 label 文件合法，`class_ids` 可以为空，表示零目标；missing / malformed label 会使生成或读取失败。原始数据 audit 中的 unknown sensor/scene 属于 fatal 问题，不能作为正常的 `sensor_type` 或 `scene_label` 继续交接。

## 0. docs/base_split_manifest.csv

用途：冻结 `base_split_v1` 的样本身份和 train/val/test，普通成员不得重新随机划分。

| 字段 | 含义 |
| --- | --- |
| `filename` | 唯一图像文件名，不包含目录。 |
| `split` | 固定为 `train/val/test` 之一。 |
| `group` | `group_span=10` 对应的防泄漏分组。 |
| `sensor_type` | `IR` 或 `SAR`。 |
| `scene_label` | `air/sea/urban/forest`。 |
| `image_sha256` | 原始图片 SHA256。 |
| `label_sha256` | 原始标签 SHA256。 |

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
| `image_path` | 相对于该 split manifest 的 YOLO 图像路径。 |
| `label_path` | 相对于该 split manifest 的 YOLO 标签路径。 |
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
| `image_path` | 相对于 `docs/scene_manifest.csv` 的图像路径。 |
| `split` | 数据划分，取值为 `train/val/test`。 |
| `scene_label` | 场景标签，当前为 `air/sea/urban/forest`。 |
| `sensor_type` | 传感器类型，当前为 `IR` 或 `SAR`。 |
| `process_version` | 图像处理版本，例如 `raw`、`denoise`、`sar_denoise`。 |

注意：`scene_label` 来自文件名或 manifest 中已经确认的信息，不包含天气、遮挡、干扰等弱标签。

## 4. docs/incremental_split_manifest.csv

用途：增量学习数据清单，给同学 5 使用。

| 字段 | 含义 |
| --- | --- |
| `image_path` | 相对于该 manifest 的图像路径。 |
| `label_path` | 相对于该 manifest 的 YOLO 标签路径。 |
| `split` | 数据划分，取值为 `train/val/test`。 |
| `stage` | 增量阶段，当前为 `base_train/base_val/base_test`。 |
| `class_ids` | 该图像中出现的类别 ID，多个类别用 `|` 分隔。 |
| `sensor_type` | 传感器类型，当前为 `IR` 或 `SAR`。 |
| `scene_label` | 场景标签，当前为 `air/sea/urban/forest`。 |

当前版本不随意创造新类别。后续如果比赛要求增量轮次，可追加 `incremental_round_1` 等 stage。

## 5. artifacts/incremental_round_1/

用途：R2 官方类别增量 Round 1 的本地只读准备产物。使用 `tools.prepare_incremental_round` 由受限官方数据建立；整个目录被 Git 忽略，不传图像、标签或权重。

| 文件 | 用途 |
| --- | --- |
| `audit/data_manifest.csv` | 源包本地审计清单，保留本机绝对路径，仅用于核对。 |
| `audit/label_check_report.md` | 源包标签检查报告。 |
| `classes.txt` | 从官方包复制并 hash 核对的六类定义，ID 0-5 不得重排。 |
| `incremental_manifest.csv` | 两个模态视图的总清单，路径相对该文件。 |
| `views/ir/incremental_manifest.csv` | IR 训练清单，140 张中的 IR 100 张。 |
| `views/sar/incremental_manifest.csv` | SAR 训练清单，140 张中的 SAR 40 张。 |
| `source_snapshot.json` | 源图像/标签和本地副本 SHA256 记录。 |

两个 sensor manifest 的字段固定为 `image_path,label_path,split,stage,class_ids,sensor_type,scene_label`。`split=incremental`、`stage=incremental_round_1`；`class_ids` 保留源标签中出现的类 ID 用于审计，而视图内 `label_path` 指向的复制标签只保留新类 4/5。IR manifest 只能用于 `det_ir`，SAR manifest 只能用于 `det_sar`。
