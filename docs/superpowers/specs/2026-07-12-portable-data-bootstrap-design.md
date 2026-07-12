# 可移植数据初始化与冻结划分设计

## 1. 目标

让每位成员在任意本地仓库路径下，使用同一份原始 750 样本数据，一条命令生成完全一致的 `train/val/test = 540/104/106` 数据资产。成员不能因 seed、文件遍历顺序或安装路径不同得到另一套测试集。

仓库不提交原始图像、YOLO 物化数据或模型权重，只提交路径无关的标准划分、相对路径 manifest、生成工具、校验规则和使用说明。

## 2. 方案选择

采用“canonical split + 本地 bootstrap”方案：

1. 数据负责人用 `seed=20260705`、`group_span=10` 冻结一次标准划分；
2. 仓库提交 `docs/base_split_manifest.csv`，记录样本身份、split 与哈希，不记录绝对路径；
3. 普通成员运行 `tools/bootstrap_local_data.py --source <本地原始数据>`；
4. 工具按 canonical split 物化本机 `artifacts/yolo_dataset`，不重新随机划分；
5. tracked 下游 manifest 使用相对于 manifest 文件自身的路径；
6. Dataset 从 manifest 所在目录解析相对路径，同时兼容旧绝对路径。

只固定 README 命令无法阻止成员输错 seed；只固定 seed 也不能防止输入数据或划分代码变化。canonical split 是正式实验的唯一 split 身份来源。

## 3. 标准划分文件

新增 `docs/base_split_manifest.csv`，每行字段为：

```text
filename,split,group,sensor_type,scene_label,image_sha256,label_sha256
```

约束：

- 恰好 750 行；
- train/val/test 恰好 540/104/106；
- `filename` 唯一，且只表示文件名，不包含目录；
- split 只能是 `train / val / test`；
- sensor 只能是 `IR / SAR`；
- scene 只能是 `air / sea / urban / forest`；
- image 与 label SHA256 均为 64 位小写十六进制；
- 同一 filename 不得跨 split 出现。

新增 `configs/data_split_v1.yaml`，记录：

```yaml
version: base_split_v1
canonical_manifest: docs/base_split_manifest.csv
seed: 20260705
group_span: 10
expected_counts:
  train: 540
  val: 104
  test: 106
classes:
  - soldier
  - small_aircraft
  - warship
  - tank
```

seed 和 group-span 只用于追溯标准划分的来源，bootstrap 不根据它们重新抽签。

## 4. 一键本地初始化

新增 `tools/bootstrap_local_data.py`：

```powershell
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
```

默认读取 `configs/data_split_v1.yaml`，输出到 `artifacts/yolo_dataset`。执行顺序：

1. 只读审计原始数据；
2. 校验图片数、标签数、classes 和审计问题；
3. 按 filename 对齐 canonical split；
4. 拒绝缺少样本、额外样本、重复 filename、图片哈希变化或标签哈希变化；
5. 严格按 canonical split 物化 images/labels；
6. 生成本机 `dataset.yaml`、相对路径 `split_manifest.csv/json`；
7. 校验 tracked scene/incremental manifest 可解析且首尾样本可读取；
8. 输出 JSON 初始化报告，包括版本、计数、校验结果和本机输出路径。

工具支持 `--config`、`--output`、`--scene-manifest` 和 `--incremental-manifest`，便于测试和特殊环境；普通成员无需填写 seed 或 group-span。

## 5. 路径规则

路径分为两类：

- 本地生成且被 Git 忽略的文件允许包含本机绝对输出根，例如 bootstrap 最终报告；
- Git 跟踪的 manifest 禁止包含盘符、UNC 根目录、Unix 根目录或 `.worktrees` 路径。

具体格式：

- `artifacts/yolo_dataset/split_manifest.csv/json` 中路径相对于该 manifest 所在的数据集根，例如 `images/train/a.png`；
- `docs/scene_manifest.csv` 中路径相对于 `docs/`，例如 `../artifacts/yolo_dataset/images/train/a.png`；
- `docs/incremental_split_manifest.csv` 同理包含 `../artifacts/.../images` 与 `../artifacts/.../labels`；
- `MultiModalManifestDataset` 对相对路径执行 `(manifest_path.parent / value).resolve()`；绝对路径保持兼容。

`dataset.yaml` 是每位成员本地生成、被 Git 忽略的运行文件，可记录本机物化根；正式 split 身份不由该路径决定。

## 6. 现有命令兼容

`tools/prepare_yolo_dataset.py` 保留原有 `--seed`、`--group-span` 命令，用于数据负责人研究或生成候选划分，但新增 `--split-manifest` 后优先消费 canonical split。

正式比赛训练和团队复现实验只允许使用 bootstrap/canonical 模式。随机模式生成的数据不得冒充 `base_split_v1`。

`build_scene_manifest.py` 与 `build_incremental_manifest.py` 改为：

- 正确解析输入 split manifest 的相对路径；
- 默认向输出 manifest 写相对于输出文件自身的路径；
- 保持读取旧绝对路径兼容。

## 7. 测试与错误处理

新增或扩展测试覆盖：

- 相同数据位于不同临时根目录，生成的 filename/split/hash 完全一致；
- 改变 CLI seed 不影响 canonical 模式；
- 缺图、额外图、标签变更、哈希变更均明确失败；
- split manifest 不含绝对路径；
- scene/incremental manifest 不含绝对路径；
- Dataset 在非仓库当前目录下仍能读取相对路径；
- train/val/test 数量和 image-label stem 对齐；
- 旧绝对路径 manifest 仍可读取；
- 全量 pytest 无回归。

错误输出必须指出样本 filename 和失败类型，不静默跳过，不自动修改原始数据。

## 8. 文档更新

更新：

- 根 `README.md`：新增成员首次数据初始化步骤和“不得自行选择 seed”；
- `data_pipeline/README.md`：说明 canonical split、bootstrap、相对路径与负责人维护模式；
- `docs/data_engineering_handoff.md`：同学 3/4/5 的本地准备命令；
- `docs/manifest_schema.md`：相对路径解析基准和 canonical split 字段；
- `docs/call_examples.md`：所有训练示例前增加 bootstrap；
- `docs/issue_backlog.md`：将可移植数据交付作为同学 2 的验收条件。

文档明确：Git pull 只提供代码和 split 身份；成员还必须持有经哈希匹配的原始数据并运行 bootstrap，Git 不分发受限图片。

## 9. 非目标

- 不上传原始数据或生成后的 `artifacts/`；
- 不修改任何原始图像、标签或 classes；
- 不重新选择 seed，不改变 540/104/106；
- 不假设 IR/SAR 空间配准；
- 不实现场景、检测、增量或部署模型；
- 不把天气、遮挡、干扰增加为监督标签。
