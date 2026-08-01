# 多模态数据工程模块

## 负责人

同学 2，多模态数据工程师；该岗位是全项目数据源头和模型训练前置条件，优先级最高。

## 模块职责

审计只读原始数据、校验 YOLO 标签、维护冻结的 canonical split、构建 YOLO 目录与可移植 manifest、维护候选图像处理版本，并提供供场景、检测、增量学习复用的 Dataset。负责数据资源说明和下游数据交接；IR 与 SAR 在无配对证据时分开处理，不强制执行空间对齐或同步增强。

## 代码放置位置

`data_pipeline/`、数据类命令位于 `tools/`，专项说明位于 `docs/data_engineering_*.md`、`docs/manifest_schema.md` 和 `docs/call_examples.md`。

## 当前状态

`complete`（正式数据工程 v1）：最初的 MVP 已通过审计、测试和下游交接升级为正式基础。750 样本 manifest、固定 train/val/test、YOLO 导出、raw/denoise 等候选处理与 Dataset 已可用。#16 的 canonical IR/SAR sensor views 实现已在本分支完成，入口现可供本地生成；[#17](https://github.com/LH-star/XA-202601-agent-demo/issues/17) 使用 IR 视图，[#18](https://github.com/LH-star/XA-202601-agent-demo/issues/18) 使用 SAR 视图。[#33](https://github.com/LH-star/XA-202601-agent-demo/issues/33) 仍是独立且暂缓的增强候选与排除清单工作，不阻塞 raw baseline。

### 当前代码与实际作用

- `dataset.py`：实现 `MultiModalManifestDataset`，支持 detection/classification 两种读取模式；默认返回 `PIL.Image`，可传入 `transform`。`pil_to_chw_float32` 会执行 `/255` 并输出 CHW、float32、`[0,1]` NumPy 数组。
- `augmentation_ir.py`、`augmentation_sar.py`：分别保存 IR/SAR 的候选处理参数，不负责修改原始数据。
- `tools/audit_dataset.py`：审计坏图、标签、类别、bbox、尺寸和 SHA256。
- `tools/bootstrap_local_data.py`：普通成员唯一的正式数据初始化入口；校验 canonical split 与逐样本哈希并生成本机 artifacts。
- `tools/build_sensor_yolo_views.py`：由冻结的 `base_split_v1` 生成可移植的 sensor-only YAML/TXT；只过滤 canonical 路径，不复制图像或标签。
- `tools/prepare_yolo_dataset.py`：按固定 seed 和 group-span 生成可复现 YOLO 划分。
- `tools/make_processed_yolo_dataset.py`：实际生成候选处理数据集，只处理图像并保留标签与 split。
- `tools/build_scene_manifest.py`、`tools/build_incremental_manifest.py`：生成下游场景识别和增量学习清单。

当前结论：该模块是仓库中完成度最高的业务模块，代码、schema、`base_split_v1` 和相对路径 manifest 可向同学 3、4、5 交接。成员需持有哈希匹配的受限原始数据并运行 bootstrap；它不负责训练场景、检测或增量模型。

## 严格数据行为

- processed 数据集的输出目录必须不存在或为空，并且不得与输入目录重叠（包括互为父子目录）；工具不会清空调用方已有的非空目录。
- `base_split_v1` 和 raw 物化采用 `copy + verify`：新文件独立复制，已存在文件必须通过 SHA256 核对，禁止 hardlink，避免修改生成数据时连带改变受限源数据。
- 已存在但内容为空的空 label 文件合法，表示零目标样本；missing / malformed label 会失败，不能把缺失或损坏标签静默当成空样本。
- CLAHE 必须安装 OpenCV；依赖缺失或处理失败会给出明确错误，无静默 fallback，也不会改用另一种均衡化算法冒充 CLAHE。
- `docs/base_split_manifest.csv` 以及可移植下游 `split_manifest.csv`、`scene_manifest.csv`、`incremental_split_manifest.csv` 使用相对路径，并以各自 manifest 文件所在目录为解析基准。
- `artifacts/data_manifest.csv` 是本地只读审计产物，为核对受限数据身份而保留受限原始数据绝对路径；它不得提交或共享，不属于可移植下游 manifest。
- audit 中的 unknown sensor/scene 是 fatal 问题；未知传感器或场景元数据不能进入正式划分和训练。

## 上一版与当前版

**上一版：**检测 Dataset 可能跳过格式错误的标签行，缺失 label 可能被当成空目标；分类 Dataset 对未知 `scene_label` 可能返回 `target = -1`。

**当前版：**

- 已存在但内容为空的空 label 文件仍然合法，表示零目标；共享严格 YOLO parser 和 Dataset 会让 missing、malformed、非法 UTF-8、非有限数值与越界框失败。
- `MultiModalManifestDataset(mode="detection")` 使用共享严格 YOLO parser，不再自行容错或跳过坏行。
- audit、bootstrap、prepare 与 YOLO 物化/构建流程会拒绝图像和标签 stem 大小写（case）不一致；直接使用 Dataset 时只按 manifest 的 `label_path` 读取标签，不重新配对或核对图像与标签 stem。
- `MultiModalManifestDataset(mode="classification")` 遇到未知 `scene_label` 会抛出 `InputError`，不再返回 `target = -1`。
- 可移植下游 manifest 中的路径相对于自身目录解析；`artifacts/data_manifest.csv` 继续作为本地绝对路径审计产物，不得提交或共享。
- 调用方不能依赖输出目录中的 stale extra files、hardlink 或 partial success metadata；只有完整校验并发布成功的结果才能消费。

**兼容性：**Dataset 构造函数和正常样本的返回结构保持不变；依赖容错、跳行、缺失标签空目标或 `-1` 分类标签的调用方必须修改。

**负责人需要操作：**同学 3/4/5 应通过正式 manifest 和 Dataset 读取数据，不自行解析标签；负样本必须提供存在但为空的 label 文件；捕获 `InputError` 后应将其作为数据修复信号，不伪造样本继续训练。

## MVP/reference 边界

- `dataset.py`、IR/SAR 参数预设和数据类工具已经是正式数据工程 v1，不属于等待正式模型后删除的 MVP 代码。
- raw、CLAHE、denoise、sharpen 等是候选数据版本；只有实验结果支持时才能成为推荐版本，候选本身不等于默认方案。
- `docs/base_split_manifest.csv` 是正式 split 身份来源，不含本地路径；scene/incremental manifest 相对于自身目录解析。
- 本模块没有在线模型 reference，不得为了配合 Demo 在这里实现 Scene、Detector 或 Incremental 算法。

**退役条件：**数据工程 v1 不整体退役。单个候选处理版本只有在参数、引用和实验记录均已迁移，且没有任何下游数据版本继续使用时，才能通过数据版本评审停止维护；原始审计、冻结 split、manifest schema 和 Dataset 始终保留。

### 负责人接下来要完成的事项

- #16 的 IR/SAR sensor-only YAML/TXT 入口已在本分支可用；#17 仅接收 IR 视图，#18 仅接收 SAR 视图，不手工复制数据。
- #33 当前暂缓；重开后再生成三档 denoise 与 SAR-only denoise 候选，候选处理不反向阻塞 #17/#18 的 raw baseline。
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
# 普通成员：验证原始数据并严格生成 base_split_v1，不自行选择 seed。
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"

# 数据负责人研究候选划分时才直接调用；不得冒充正式 base_split_v1。
python -m tools.prepare_yolo_dataset --source "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train" --output artifacts\yolo_dataset --seed 20260705 --group-span 10
```

### 生成 IR/SAR 检测训练视图

先运行 `bootstrap_local_data`，再从仓库根目录执行：

```powershell
python -m tools.build_sensor_yolo_views --input artifacts\yolo_dataset --manifest docs\base_split_manifest.csv --output artifacts\yolo_dataset\views
```

生成的 views 是本地生成产物，不提交到仓库（views are local generated artifacts and not committed）。IR 训练入口为 `artifacts/yolo_dataset/views/ir/dataset.yaml`，其 train / val / test 计数固定为 `380 / 77 / 83`，交接给 #17；SAR 训练入口为 `artifacts/yolo_dataset/views/sar/dataset.yaml`，计数固定为 `160 / 27 / 23`，交接给 #18。每个视图目录都包含对应的 `train.txt`、`val.txt` 与 `test.txt`。

它与此前统一的 raw `dataset.yaml` 的区别只在于按传感器过滤 canonical 路径；classes 映射、图像、标签、冻结的 canonical split 与训练流程都不变。下游不得再过滤、复制或重新随机划分数据。

重复运行行为：同一完整输出再次运行时不写入即可成功；输出不完整、被篡改或含额外成员时会拒绝且不覆盖。same exact existing output is no-write success; divergent output rejected。失败的 staging 会保留并报告，以便检查。staging 的威胁边界是正常调用者拥有私有随机 stage，生成期间同一用户不得进行并发修改。

完整数据命令和候选增强见 [根 README](../README.md) 的文档导航与 `docs/data_engineering_handoff.md`。

## 测试

```powershell
python -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_engineering_manifests.py tests/test_data_bootstrap.py tests/test_sensor_yolo_views.py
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
