# XA-202601 数据工程岗位报告

## 1. 岗位定位

同学 2 是全项目的数据源头，负责把原始 IR/SAR 数据整理成可训练、可复现、可审计的数据资产。岗位职责包括：原始数据清洗、统一分辨率检查、归一化接口、噪声过滤、亮度校正、数据增强模块、Dataset 读取代码、数据划分和标注格式转换。

本岗位不负责包揽全部模型训练，也不假设 IR/SAR 已经空间配准。数据工程的重点是保证下游场景识别、目标检测、增量学习、系统集成和部署模块拿到一致的数据接口。

## 2. 原始数据概况

当前数据集审计结果如下：

| 项目 | 数量 |
| --- | ---: |
| 图像总数 | 750 |
| 标签总数 | 750 |
| bbox 总数 | 2957 |
| 类别数 | 4 |
| IR 图像 | 540 |
| SAR 图像 | 210 |
| 图像尺寸 | 640x512 |

场景分布：

| scene_label | 数量 |
| --- | ---: |
| air | 175 |
| sea | 169 |
| urban | 203 |
| forest | 203 |

目标类别来自 `classes.txt`：

| id | class |
| ---: | --- |
| 0 | soldier |
| 1 | small_aircraft |
| 2 | warship |
| 3 | tank |

## 3. 数据审计方法

审计脚本：

```text
tools/audit_dataset.py
```

审计内容：

- 坏图检查：使用图像库打开并验证图像文件。
- 缺标签检查：确认每张图像存在同名 `.txt` 标签。
- 孤立标签检查：确认每个标签存在同名图像。
- 空标签检查：记录没有 bbox 的标签文件。
- 类别越界检查：确认 YOLO class id 在 `classes.txt` 范围内。
- bbox 越界检查：确认 YOLO 归一化中心点、宽高和边界合法。
- image-label stem 对应检查：避免图像和标签错配。
- SHA256 记录：为每张图像计算哈希，支持复现和追踪。
- 尺寸统计：确认图像尺寸分布。

审计输出：

```text
artifacts/data_manifest.csv
docs/label_check_report.md
```

当前结论：没有坏图、缺标签、空标签、类别越界或明显 bbox 越界。

## 4. 数据划分方法

划分脚本：

```text
tools/prepare_yolo_dataset.py
```

参数：

```text
seed = 20260705
group-span = 10
```

上述参数只用于数据负责人首次产生标准划分。团队正式实验已将结果冻结为 `base_split_v1`，逐样本身份、split、group 和图片/标签 SHA256 记录在 `docs/base_split_manifest.csv`。普通成员不得重新选择 seed，而是运行：

```powershell
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
```

工具验证成员本地原始数据与 canonical split 完全一致后，生成本机 `artifacts/yolo_dataset`。scene/incremental manifest 使用相对于自身文件的路径，仓库安装位置不同不会改变 split。

划分结果：

| split | 数量 |
| --- | ---: |
| train | 540 |
| val | 104 |
| test | 106 |

为避免不同成员自行重新划分，仓库同时冻结了按传感器拆分的 canonical view：

| sensor_type | train / val / test |
| --- | --- |
| IR | IR train/val/test = 380/77/83 |
| SAR | SAR train/val/test = 160/27/23 |

两个传感器视图合并后仍严格等于 `540/104/106`，不会额外复制样本，也不会改变任何样本的 split 身份。

采用 group split 的原因：文件编号相邻的样本可能存在相似场景、相似成像条件或相近采样来源。如果直接随机打散，训练集和验证/测试集之间可能出现相邻样本泄漏。`group-span=10` 将相邻编号样本按组划分，减少泄漏风险。

## 5. YOLO 数据格式转换

raw YOLO 数据集输出目录：

```text
artifacts/yolo_dataset/
├── dataset.yaml
├── split_manifest.json
├── split_manifest.csv
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

标准训练入口：

```text
artifacts/yolo_dataset/dataset.yaml
```

该目录不覆盖原始数据，图像和标签通过复制或硬链接生成。

## 6. 图像增强候选

当前支持的候选处理：

| 版本 | 说明 |
| --- | --- |
| raw | 不做图像处理，作为主基准。 |
| CLAHE | 对比度增强，已验证但不作为默认方向。 |
| denoise | 中低强度去噪，当前作为候选方向。 |
| sharpen | 锐化，已验证但不作为默认方向。 |
| denoise_light | 轻量去噪，median filter size 3。 |
| denoise_medium | 中等去噪，median filter size 5。 |
| denoise_strong | 强去噪，median filter size 7。 |
| SAR denoise | IR 保持 raw，SAR 使用 denoise。 |

增强脚本：

```text
tools/make_processed_yolo_dataset.py
```

重要约束：

- 只处理 images。
- 不修改 labels。
- 保留 train/val/test 划分。
- 复制 split manifest 和 dataset.yaml。
- 每个候选版本生成 `augmentation_report.md`。
- 不做无依据的 IR/SAR 同步增强。

## 7. 增强实验结果

已有 10 epoch 检测 baseline：

| 数据版本 | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| raw | 0.89928 | 0.80479 | 0.84397 | 0.41205 |
| CLAHE - raw | -0.01437 | -0.03566 | -0.01025 | +0.01331 |
| denoise - raw | -0.01313 | +0.00354 | +0.00646 | +0.00499 |
| sharpen - raw | +0.00322 | -0.04047 | -0.03037 | -0.00282 |

结论：

- raw 是主基准，默认训练和答辩展示以 raw 为主。
- denoise 小幅提升 Recall、mAP50 和 mAP50-95，保留为可复现实验候选，但不替换 raw 主基准。
- CLAHE 对 mAP50-95 有轻微提升，但 Precision、Recall、mAP50 下降，不适合作为默认全局预处理。
- sharpen 造成 Recall 和 mAP50 明显下降，不适合作为默认全局预处理。
- `denoise_light/medium/strong` 与 SAR-only denoise 的生成能力和参数记录已交付；增强候选研究已收口，不再作为比赛交付阻塞项。

## 8. 场景识别数据支持

场景识别清单：

```text
docs/scene_manifest.csv
```

字段：

```text
image_path
split
scene_label
sensor_type
process_version
```

用途：同学 3 可直接用该文件训练 `air/sea/urban/forest` 场景识别模型，并保留 split 和 sensor 信息。

## 9. 增量学习数据支持

增量学习清单：

```text
docs/incremental_split_manifest.csv
```

字段：

```text
image_path
label_path
split
stage
class_ids
sensor_type
scene_label
```

基础数据 stage：

```text
base_train
base_val
base_test
```

用途：同学 5 可基于该清单构建 base 阶段训练、验证和测试。

官方 R2 Round 1 增量训练包已经独立审计和准备：共 140 张图像、140 个标签、1006 个 bbox，其中 IR 100、SAR 40，新增类别 ID 固定为 4/5。增量训练入口只接受 `split=incremental`、`stage=incremental_round_1` 的新类标注视图，并拒绝 base 图像和标签。准备过程只读原始包，无 fatal 排除样本；正式精度仍必须等待官方增量测试集，不能用训练数据代替测试结果。

## 10. 公共 Dataset 读取层

文件：

```text
data_pipeline/dataset.py
```

支持模式：

- `detection`: 返回 image、YOLO labels、sensor_type、scene_label、split。
- `classification`: 返回 image、scene target、sensor_type、scene_label、split。

默认返回 PIL Image。可传入：

```python
from data_pipeline.dataset import pil_to_chw_float32
```

将图像转为 CHW、float32、范围 `[0, 1]` 的 NumPy 数组。

## 11. 与其他岗位的关系

| 岗位 | 使用数据工程输出 |
| --- | --- |
| 同学 1 系统集成 | 使用 `docs/call_examples.md` 和 Dataset 接口串联 pipeline。 |
| 同学 3 场景识别 | 使用 `docs/scene_manifest.csv` 和 classification Dataset。 |
| 同学 4 目标检测 | 使用 `artifacts/yolo_dataset/dataset.yaml` 和增强候选 dataset.yaml。 |
| 同学 5 增量学习 | 使用 `docs/incremental_split_manifest.csv`。 |
| 同学 6 部署 | 复用预处理逻辑，并记录部署端预处理耗时。 |

## 12. 当前完成度与外部待办

已完成：

- 数据工程 MVP。
- 数据审计与报告。
- 固定 seed 的初始 group split，并冻结为 `base_split_v1` canonical manifest。
- 一键本地 bootstrap、逐样本 SHA256 校验和跨机器相对路径读取。
- YOLO 数据格式转换。
- raw、CLAHE、denoise、sharpen 第一轮增强对比。
- denoise 参数细化与 SAR 分模态增强候选生成能力。
- 增强候选研究已收口，raw 保持正式默认，候选版本不覆盖原图。
- 场景识别 manifest。
- 增量学习 manifest。
- R2 Round 1 增量数据审计、IR/SAR 独立视图、训练隔离和 GPU 重训交接。
- 公共 Dataset 读取层。
- 组内交接文档和字段 schema。

数据工程岗位的仓库内工作已经收尾。项目剩余事项不是继续试验数据增强，而是三个外部依赖：官方增量测试集到达后评估 New-mAP50、旧类保持率和 KRR；在真实昇腾 310B 环境完成 ATC/ACL、OM、FPS 和 P95 验证；最后汇编比赛提交包、报告和演示视频。在这些输入到达前，现有 manifest、固定划分、哈希审计和本地 bootstrap 是团队唯一的数据事实源。
