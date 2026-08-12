# Canonical IR/SAR YOLO 训练视图设计

## 背景

Issue #16（`W2-S2-02`）要求从冻结的 `base_split_v1` 和本机
`artifacts/yolo_dataset` 生成 IR、SAR 两套可直接交给检测训练的 YOLO
视图。视图只能筛选 canonical 数据集中的图像路径，不能复制图像或标签、
不能重新随机划分，也不能修改标签内容。

该交付只解除 Issue #17、#18 的数据入口阻塞；增强候选、排除清单和模型训练
不属于本次范围。

## 目标与验收

新增公共命令：

```powershell
python -m tools.build_sensor_yolo_views `
  --input artifacts\yolo_dataset `
  --manifest docs\base_split_manifest.csv `
  --output artifacts\yolo_dataset\views
```

命令生成：

```text
views/
├── ir/
│   ├── dataset.yaml
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
└── sar/
    ├── dataset.yaml
    ├── train.txt
    ├── val.txt
    └── test.txt
```

固定数量为：

| 视图 | train | val | test |
| --- | ---: | ---: | ---: |
| IR | 380 | 77 | 83 |
| SAR | 160 | 27 | 23 |

同时必须满足：每个视图只有目标传感器；所有样本属于 canonical split；图像和
标签 stem 一一对应；本机图像、标签和 split 内容不变；重复运行得到相同字节；
生成结果不包含个人绝对路径。

## 变更边界

实现只涉及数据工程范围：

- 新增 `tools/build_sensor_yolo_views.py`；
- 新增 `tests/test_sensor_yolo_views.py`；
- 更新 `data_pipeline/README.md` 的调用、产物和下游交接说明；
- 新增本设计文档和后续实施计划。

不修改 `detection/`、场景理解、增量学习、部署、模型配置或现有数据生成逻辑。
生成的 `artifacts/` 保持 Git 忽略，不进入提交。

## 视图格式

每个传感器目录是自包含的 YOLO 元数据入口。`dataset.yaml` 不写本机绝对
`path`，只引用同目录列表：

```yaml
train: train.txt
val: val.txt
test: test.txt
names:
  0: soldier
  1: small_aircraft
  2: warship
  3: tank
```

`names` 从本机 canonical 数据集的 `dataset.yaml` 读取并严格校验；生成视图
只保留类别映射，不复制其本机绝对 `path`。这样下游类别编号与 canonical
数据集保持一致，同时视图本身仍可移植。

列表中的每行以 `./` 开头，并相对于列表文件定位 canonical 图像，例如：

```text
./../../images/train/ir_r1_base_air_000011.png
```

Ultralytics 对以 `./` 开头的列表项按 `*.txt` 所在目录解析，因此该格式既能
直接训练，也不依赖仓库安装位置。标签继续由 YOLO 按 `images` → `labels`
约定定位，不额外生成标签列表。

## 数据读取与校验

命令先完成全部只读预检，再写任何输出：

1. 解析 canonical CSV，要求字段完整、文件名唯一，`split` 只能是
   `train/val/test`，`sensor_type` 只能是 `IR/SAR`，SHA256 必须有效。
2. 核对 canonical 总数量为 540/104/106，并核对两种传感器的固定数量。
3. 对每条记录定位 `images/<split>/<filename>` 和同 stem 的
   `labels/<split>/<stem>.txt`，要求二者均存在且为普通文件。
4. 重新计算图像和标签 SHA256，与 canonical manifest 比较；由此证明路径属于
   冻结数据，且标签未被改写。
5. 拒绝同 split 图像/标签 stem 不一致、大小写碰撞、未知传感器、重复记录、
   缺失成员或 hash 漂移。
6. 按 `split` 固定顺序和文件名排序形成计划，避免依赖文件系统枚举顺序。

现有本机 `split_manifest.csv/json` 和 `dataset.yaml` 只作为 bootstrap 产物，
不成为 split 身份来源；正式身份始终来自 `docs/base_split_manifest.csv`。

## 发布与失败行为

工具只允许在指定 `--output` 下生成 `ir/`、`sar/` 两个元数据目录。它先在
输出同级的临时 staging 目录写入并重新读取验证八个文件，再以目录重命名
发布完整结果。若输出不存在则发布；若已有输出与计划的文件集合和字节完全
一致则无写入成功返回；若已有输出不完整、被篡改或包含额外文件则明确失败，
不删除、不覆盖调用方内容。任何预检、写入或发布失败都不能留下被误认为成功
的新旧混合结果。

公共 CLI 沿用仓库约定：成功向 stdout 输出 JSON 和各传感器计数并返回 0；
已知数据、配置和文件系统错误向 stdout 输出 `{"ok": false, "error": ...}`
并返回 2，不打印 traceback。

工具不打开图像做变换、不写 `images/` 或 `labels/`、不修改 canonical
manifest，也不复制任何数据文件。

## 测试策略

`tests/test_sensor_yolo_views.py` 使用临时 synthetic canonical 数据，先写失败
测试，再补实现，覆盖：

- 正确生成两套 YAML/TXT，数量和传感器纯度准确；
- 所有列表路径可从 TXT 所在目录解析，且对应同 stem label；
- 输出不含测试机绝对路径或反斜杠；
- 打乱输入目录枚举或重复执行后八个文件字节完全一致；
- 缺图、缺 label、stem 不匹配、重复行、未知 split/sensor、错误 hash 均失败；
- 失败不会修改图像、标签、manifest 或发布部分视图；
- 模块式和脚本式入口的帮助、成功 JSON、类型化错误一致；
- 仓库 `docs/base_split_manifest.csv` 的固定 IR/SAR 数量满足 Issue 验收。

最终使用本机 bootstrap 数据运行一次正式命令，并执行 Issue 指定的定向测试和
全量测试。生成的 views 仅保留为本机验收产物，不提交 Git。

## 下游交接

Issue #17 使用 `artifacts/yolo_dataset/views/ir/dataset.yaml`，Issue #18 使用
`artifacts/yolo_dataset/views/sar/dataset.yaml`。与上一版统一 raw
`dataset.yaml` 的区别仅是训练/验证/测试入口按传感器筛选；类别映射、图片、
标签、canonical split 和检测流程均不改变。下游不得再次筛选或重新划分。
