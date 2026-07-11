# 多模态数据工程模块

## 负责人

同学 2，多模态数据工程师；该岗位是全项目数据源头和模型训练前置条件，优先级最高。

## 模块职责

审计只读原始数据、校验 YOLO 标签、以固定 seed 生成防泄漏 split、构建 YOLO 目录与 manifest、维护候选图像处理版本，并提供供场景、检测、增量学习复用的 Dataset。负责数据资源说明和下游数据交接；IR 与 SAR 在无配对证据时分开处理，不强制执行空间对齐或同步增强。

## 代码放置位置

`data_pipeline/`、数据类命令位于 `tools/`，专项说明位于 `docs/data_engineering_*.md`、`docs/manifest_schema.md` 和 `docs/call_examples.md`。

## 当前状态

`complete`（数据工程 MVP）：审计、750 样本 manifest、固定 train/val/test、YOLO 导出、raw/denoise 等候选处理与 Dataset 已可用。后续仅在不改原始数据与 split 的前提下扩展候选策略。

### 当前代码与实际作用

- `dataset.py`：实现 `MultiModalManifestDataset`，支持 detection/classification 两种读取模式；默认返回 `PIL.Image`，可传入 `transform`。`pil_to_chw_float32` 会执行 `/255` 并输出 CHW、float32、`[0,1]` NumPy 数组。
- `augmentation_ir.py`、`augmentation_sar.py`：分别保存 IR/SAR 的候选处理参数，不负责修改原始数据。
- `tools/audit_dataset.py`：审计坏图、标签、类别、bbox、尺寸和 SHA256。
- `tools/prepare_yolo_dataset.py`：按固定 seed 和 group-span 生成可复现 YOLO 划分。
- `tools/make_processed_yolo_dataset.py`：实际生成候选处理数据集，只处理图像并保留标签与 split。
- `tools/build_scene_manifest.py`、`tools/build_incremental_manifest.py`：生成下游场景识别和增量学习清单。

当前结论：该模块是仓库中完成度最高的业务模块，可直接向同学 3、4、5 提供数据资产；它不负责训练场景、检测或增量模型。

### 负责人接下来要完成的事项

- 保持原始数据、classes 和已冻结 split 不变，新增处理版本必须保留参数报告和 manifest。
- 配合同学 3/4/5 核对真实训练入口，发现字段缺口时先走契约/manifest 评审。
- 补充候选处理版本的训练结果，但不把未经实验验证的增强设为默认方案。
- 后续若引入排除样本机制，使用可追溯清单记录原因，不静默删除样本。
- 若比赛后续提供明确同帧配对关系，再新增对齐审计与同步增强测试；现阶段不得只凭文件名假设 IR/SAR 配准。

## 输入类型（v1）

离线输入是图像、YOLO 标签、`classes.txt` 与数据 manifest；在线交接使用 `FrameMeta` 与 `ImageInput`。分类读取 `scene_manifest.csv`，检测读取 split manifest/YOLO 文件对。

## 输出类型（v1）

`FrameMeta`、`ImageInput` 的可追溯来源，以及 `data_manifest.csv`、`split_manifest.csv`、`scene_manifest.csv`、`incremental_split_manifest.csv`。这些是离线数据资产，不直接产出在线模型结果。

## 必须实现的 Protocol

无在线 Protocol。Dataset 必须保持样本身份信息可映射到 `FrameMeta`，不得在模块内重新定义 v1 dataclass。

## 最小实现模板

```python
from data_pipeline.dataset import MultiModalManifestDataset

dataset = MultiModalManifestDataset("docs/scene_manifest.csv", mode="classification")
sample = dataset[0]
print(sample["image_path"], sample["sensor_type"], sample["scene_label"])
```

## 如何单独运行

```powershell
# 审计原始数据，只生成 artifacts/docs 输出。
python -m tools.audit_dataset "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train"

# 生成可复现 YOLO 划分。
python -m tools.prepare_yolo_dataset --source "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train" --output artifacts\yolo_dataset --seed 20260705 --group-span 10
```

完整数据命令和候选增强见 [根 README](../README.md) 的文档导航与 `docs/data_engineering_handoff.md`。

## 测试

```powershell
python -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_engineering_manifests.py
```

## 禁止事项

- 不修改、移动或删除原始数据；不覆盖 raw 图像。
- 不修改既有 split、类别来源或标签，除非经过数据版本评审。
- 不把天气、遮挡、干扰当作已确认监督标签。
- 不提交数据集、生成 artifacts、缓存或模型权重。

## PR 验收标准

- 审计问题、manifest 行数、split 与 image-label 对齐均可复现；
- 固定 seed、处理参数和输出版本可追溯；
- 标签内容不被候选图像处理改写；
- 下游 manifest 字段变化已同步同学 1、3、4、5。
