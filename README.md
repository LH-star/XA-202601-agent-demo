# XA-202601 IR/SAR 多模态数据工程交付

## 团队协作入口

本仓库采用两个长期分支：`master` 保存阶段验收通过的稳定版本，`develop` 用于团队集成。所有成员从 `develop` 创建短生命周期任务分支，通过 PR 合入 `develop`；禁止直接向 `master` 或 `develop` 推送。

新成员开始任务前依次阅读：

1. [团队开发协作说明](docs/team_collaboration.md)
2. [六人模块边界与接口契约](docs/module_contracts.md)
3. 自己负责模块目录下的 `README.md`
4. [四周可领取任务清单](docs/issue_backlog.md)

仓库管理员首次建立远端 `develop` 后，成员执行：

```powershell
git clone <repository-url>
cd <repository-directory>
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feat/<module>-<short-task>
```

完成任务后，只暂存本模块源码、关联测试和必要文档：

```powershell
python -m pytest -q
git status --short
git add <本模块文件> <关联测试> <必要文档>
git commit -m "feat(<module>): <简短说明>"
git push -u origin feat/<module>-<short-task>
```

随后创建 `feat/... -> develop` Pull Request。若远端尚无 `develop`，不要自行改用 `master`，由同学 1 或仓库管理员统一初始化。

本仓库是 XA-202601 项目中“同学 2：多模态数据工程师”的比赛级数据工程交付。当前重点不是训练所有模型，而是把原始 IR/SAR 数据整理成可审计、可复现、可训练、可交接的数据资产，并给场景识别、目标检测、增量学习、系统集成和部署岗位提供稳定接口。

## 当前状态

已完成：

- 原始数据审计。
- 固定 seed 的 train/val/test 划分。
- YOLO 标准数据集生成。
- raw、CLAHE、denoise、sharpen 候选处理版本。
- denoise_light、denoise_medium、denoise_strong 参数细化版本。
- IR/SAR 分模态处理版本：IR raw，SAR denoise。
- 场景识别 manifest。
- 增量学习 manifest。
- 公共 Dataset 读取层。
- 岗位交接文档、manifest schema、调用示例、比赛报告文本。

当前主结论：

- raw 作为默认主基准。
- denoise 是值得继续验证的候选预处理方向。
- CLAHE 和 sharpen 保留为已验证候选，但不作为默认全局预处理。
- 没有明确配对证据时，不做 IR/SAR 同步增强。

## 项目原则

- 不修改原始数据目录。
- 所有新增输出放到 `artifacts/` 或 `docs/` 下。
- 不强行假设 IR/SAR 空间配准。
- 没有明确配对证据，不做双模态同步增强。
- 不把晴天、雾天、雨天、遮挡、干扰当作真实监督标签。
- 当前只确认 `scene_label` 为 `air`、`sea`、`urban`、`forest`。
- 当前只确认 `sensor_type` 为 `IR`、`SAR`。
- 图像增强只作为候选策略，不覆盖 raw 原图。
- 类别名优先从 `classes.txt` 或数据集配置读取。

## 目录结构

```text
.
|-- artifacts/
|   |-- data_manifest.csv
|   |-- yolo_dataset/
|   |-- yolo_dataset_denoise/
|   |-- yolo_dataset_sharpen/
|   |-- yolo_dataset_denoise_light/
|   |-- yolo_dataset_denoise_medium/
|   |-- yolo_dataset_denoise_strong/
|   `-- yolo_dataset_sar_denoise/
|-- data_pipeline/
|   |-- dataset.py
|   |-- augmentation_ir.py
|   `-- augmentation_sar.py
|-- docs/
|   |-- label_check_report.md
|   |-- scene_manifest.csv
|   |-- incremental_split_manifest.csv
|   |-- data_engineering_handoff.md
|   |-- manifest_schema.md
|   |-- call_examples.md
|   `-- data_engineering_report.md
|-- tools/
|   |-- audit_dataset.py
|   |-- prepare_yolo_dataset.py
|   |-- make_processed_yolo_dataset.py
|   |-- build_scene_manifest.py
|   `-- build_incremental_manifest.py
`-- tests/
```

## 安装依赖

建议在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果使用 Codex 自带运行时，可通过 `.deps` 加载项目依赖：

```powershell
$env:PYTHONPATH=".deps;."
```

## 原始数据

默认原始数据目录：

```text
D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train
```

该目录应包含图像、同名 YOLO 标签文件和 `classes.txt`。本项目脚本只读取该目录，不写入、不移动、不删除原始数据。

## 数据审计

脚本：

```text
tools/audit_dataset.py
```

运行：

```powershell
python -m tools.audit_dataset "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train"
```

目的：检查坏图、缺标签、孤立标签、空标签、类别越界、bbox 越界、image-label stem 对应关系、sha256 和尺寸统计。

输出：

```text
artifacts/data_manifest.csv
docs/label_check_report.md
```

当前审计摘要：

```text
images = 750
labels = 750
boxes = 2957
classes = 4
IR = 540
SAR = 210
scene = air / sea / urban / forest
image_size = 640x512
issues = none
```

## YOLO 数据划分

脚本：

```text
tools/prepare_yolo_dataset.py
```

运行：

```powershell
python -m tools.prepare_yolo_dataset `
  --source "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train" `
  --output artifacts\yolo_dataset `
  --seed 20260705 `
  --group-span 10
```

目的：使用固定 seed 和 group split 生成可复现划分，减少相邻编号样本泄漏风险。

输出：

```text
artifacts/yolo_dataset/dataset.yaml
artifacts/yolo_dataset/split_manifest.csv
artifacts/yolo_dataset/split_manifest.json
artifacts/yolo_dataset/images/train
artifacts/yolo_dataset/images/val
artifacts/yolo_dataset/images/test
artifacts/yolo_dataset/labels/train
artifacts/yolo_dataset/labels/val
artifacts/yolo_dataset/labels/test
```

当前划分：

```text
train = 540
val = 104
test = 106
```

## 图像处理候选版本

脚本：

```text
tools/make_processed_yolo_dataset.py
```

支持模式：

```text
raw
clahe
denoise
denoise_light
denoise_medium
denoise_strong
sharpen
brightness
clahe_denoise
```

所有处理版本都满足：

- 只处理 `images/`。
- 不修改 `labels/`。
- 保留 train/val/test 划分。
- 复制并重写 `split_manifest.csv/json`。
- 生成 `dataset.yaml`。
- 生成 `augmentation_report.md`。
- 不做无依据的 IR/SAR 同步增强。

### 已有候选版本

```powershell
python -m tools.make_processed_yolo_dataset --input artifacts\yolo_dataset --output artifacts\yolo_dataset_denoise --mode denoise
```

目的：生成基础去噪候选，用于与 raw baseline 对比。

```powershell
python -m tools.make_processed_yolo_dataset --input artifacts\yolo_dataset --output artifacts\yolo_dataset_sharpen --mode sharpen
```

目的：保留已验证的 sharpen 候选，不作为当前主方向。

### 新增 denoise 参数细化版本

```powershell
python -m tools.make_processed_yolo_dataset --input artifacts\yolo_dataset --output artifacts\yolo_dataset_denoise_light --mode denoise_light
```

目的：生成轻量去噪版本，验证轻微噪声过滤是否提升检测指标。

```powershell
python -m tools.make_processed_yolo_dataset --input artifacts\yolo_dataset --output artifacts\yolo_dataset_denoise_medium --mode denoise_medium
```

目的：生成中等去噪版本，观察更强平滑是否影响小目标边缘。

```powershell
python -m tools.make_processed_yolo_dataset --input artifacts\yolo_dataset --output artifacts\yolo_dataset_denoise_strong --mode denoise_strong
```

目的：生成强去噪版本，验证过强去噪是否损失细节。

### 新增 IR/SAR 分模态版本

```powershell
python -m tools.make_processed_yolo_dataset --input artifacts\yolo_dataset --output artifacts\yolo_dataset_sar_denoise --ir-mode raw --sar-mode denoise
```

目的：IR 保持 raw，只对 SAR 去噪，验证分模态处理是否优于全局处理。

## 增强实验结论

已有 10 epoch baseline：

| 数据版本 | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| raw | 0.89928 | 0.80479 | 0.84397 | 0.41205 |
| CLAHE - raw | -0.01437 | -0.03566 | -0.01025 | +0.01331 |
| denoise - raw | -0.01313 | +0.00354 | +0.00646 | +0.00499 |
| sharpen - raw | +0.00322 | -0.04047 | -0.03037 | -0.00282 |

结论：

- raw 是主基准。
- denoise 小幅提升 Recall、mAP50 和 mAP50-95，可作为候选预处理继续验证。
- CLAHE 和 sharpen 不适合作为默认全局预处理。
- 下一步优先训练 `denoise_light/medium/strong` 和 `sar_denoise`。

## 场景识别 manifest

脚本：

```text
tools/build_scene_manifest.py
```

运行：

```powershell
python -m tools.build_scene_manifest `
  --input artifacts\yolo_dataset `
  --output docs/scene_manifest.csv `
  --process-version raw
```

目的：给同学 3 场景识别模型提供统一清单。

字段：

```text
image_path,split,scene_label,sensor_type,process_version
```

## 增量学习 manifest

脚本：

```text
tools/build_incremental_manifest.py
```

运行：

```powershell
python -m tools.build_incremental_manifest `
  --input artifacts\yolo_dataset `
  --output docs\incremental_split_manifest.csv
```

目的：给同学 5 增量学习模块提供 base 阶段数据清单。

字段：

```text
image_path,label_path,split,stage,class_ids,sensor_type,scene_label
```

当前 stage：

```text
base_train
base_val
base_test
```

## 公共 Dataset 读取层

文件：

```text
data_pipeline/dataset.py
```

支持模式：

- `detection`：读取 image、YOLO labels、sensor_type、scene_label、split。
- `classification`：读取 image、scene target、sensor_type、scene_label、split。

默认返回 RGB `PIL.Image`。如果需要 CHW、float32、`[0, 1]` 归一化数组，可传入 `pil_to_chw_float32`：

```python
from data_pipeline.dataset import MultiModalManifestDataset, pil_to_chw_float32

dataset = MultiModalManifestDataset(
    "docs/scene_manifest.csv",
    mode="classification",
    transform=pil_to_chw_float32,
)

sample = dataset[0]
print(sample["image"].shape, sample["target"], sample["sensor_type"])
```

## 交接文档

面向其他岗位的文档：

```text
docs/data_engineering_handoff.md
docs/manifest_schema.md
docs/call_examples.md
docs/data_engineering_report.md
```

用途：

- `data_engineering_handoff.md`：说明数据工程模块输入、输出、下游岗位如何使用。
- `manifest_schema.md`：解释所有 manifest 字段。
- `call_examples.md`：给同学 1/3/4/5 的最小调用示例。
- `data_engineering_report.md`：可直接放入比赛报告或答辩材料。

## 测试与验收

运行测试：

```powershell
python -m pytest -q
```

当前验证结果：

```text
26 passed
```

manifest 行数：

```text
artifacts/data_manifest.csv = 750
docs/scene_manifest.csv = 750
docs/incremental_split_manifest.csv = 750
```

image-label 对齐：

```text
artifacts/yolo_dataset: train 540/540, val 104/104, test 106/106
artifacts/yolo_dataset_denoise: train 540/540, val 104/104, test 106/106
artifacts/yolo_dataset_sharpen: train 540/540, val 104/104, test 106/106
artifacts/yolo_dataset_denoise_light: train 540/540, val 104/104, test 106/106
artifacts/yolo_dataset_denoise_medium: train 540/540, val 104/104, test 106/106
artifacts/yolo_dataset_denoise_strong: train 540/540, val 104/104, test 106/106
artifacts/yolo_dataset_sar_denoise: train 540/540, val 104/104, test 106/106
```

## 下一步 YOLO 训练命令

```powershell
yolo detect train data=artifacts/yolo_dataset_denoise_light/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_denoise_light_10epoch
```

目的：验证轻量去噪候选。

```powershell
yolo detect train data=artifacts/yolo_dataset_denoise_medium/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_denoise_medium_10epoch
```

目的：验证中等去噪候选。

```powershell
yolo detect train data=artifacts/yolo_dataset_denoise_strong/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_denoise_strong_10epoch
```

目的：验证强去噪是否损失检测细节。

```powershell
yolo detect train data=artifacts/yolo_dataset_sar_denoise/dataset.yaml model=yolov8n.pt imgsz=640 epochs=10 batch=4 workers=0 name=baseline_sar_denoise_10epoch
```

目的：验证 SAR-only 去噪是否优于全局去噪。

## 比赛交付完成度

数据工程岗位已经达到比赛级接口交付状态：数据审计、固定划分、YOLO 格式、增强候选、manifest、Dataset、交接文档和岗位报告均已完成。后续主要工作是补充新候选的 YOLO 训练结果，并与同学 1、3、4、5、6 做最终联调。
