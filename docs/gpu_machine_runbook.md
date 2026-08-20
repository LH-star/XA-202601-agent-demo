# GPU 电脑运行手册：Decision v2 OOF 实验

本手册给有 NVIDIA CUDA GPU 的执行者使用。目标是在本机复现固定数据划分，生成 Decision v2 的 OOF 检测证据、候选策略权重和验证集比较报告。

不要把原始数据、`artifacts/`、模型权重或运行输出提交到 GitHub。不要手工调整 train/val/test，也不要把 `test` 用于本手册中的训练、选权重或策略比较。

## 0. 开始前确认

- 本 PR 已合入 `develop` 后，再按下面步骤操作。
- 机器有可用的 NVIDIA CUDA GPU，并已具备与其驱动匹配的 GPU 版 PyTorch。
- 你拥有本机可读的受限原始数据目录，例如 `D:\\datasets\\datasets_r1_base_train`。
- 磁盘必须能容纳本地数据副本和模型运行输出；数据和结果都只保留在本机 `artifacts/`。

## 1. 同步代码与创建环境

在 PowerShell 中执行：

```powershell
git clone https://github.com/LH-star/XA-202601-agent-demo.git
cd XA-202601-agent-demo
git switch develop
git pull --ff-only origin develop

py -3.11 -m venv .venv
& ".\\.venv\\Scripts\\Activate.ps1"
python -m pip install --upgrade pip
```

先根据本机 CUDA 驱动从 PyTorch 官方渠道安装匹配的 GPU 版 `torch` 与 `torchvision`。不要把 CPU 版 PyTorch 当作训练环境。之后安装仓库依赖：

```powershell
python -m pip install -r requirements.txt
python -m pip install -r scene_understanding/requirements.txt
python -m pip install -r detection/requirements.txt
```

`detection/requirements.txt` 已声明 Ultralytics 和 OpenCV。不要额外安装 `opencv-python-headless`，否则可能产生两个 `cv2` provider。

## 2. 构建固定本地数据

每台电脑都必须由同一工具从自己的受限源目录生成数据，不能手工复制或自行设置随机种子：

```powershell
& ".\\.venv\\Scripts\\python.exe" -m tools.bootstrap_local_data `
  --source "D:\\datasets\\datasets_r1_base_train"
```

成功后，本机应存在：

```text
artifacts/yolo_dataset/
docs/scene_manifest.csv
docs/incremental_split_manifest.csv
```

固定划分是 `train=540`、`val=104`、`test=106`。`docs/base_split_manifest.csv` 是团队共同的冻结索引；本机生成的数据必须与其 SHA256 匹配。

## 3. 检查 CUDA 与数据状态

```powershell
& ".\\.venv\\Scripts\\python.exe" -m tools.check_training_environment
& ".\\.venv\\Scripts\\python.exe" -m pytest -q `
  tests/test_data_bootstrap.py `
  tests/test_data_engineering_manifests.py `
  tests/test_decision_v2_oof_runner.py
```

第一条命令的 JSON 中必须看到 `cuda: true`，并且 `torch`、`ultralytics`、OpenCV 都可导入。若 `cuda: false`，停止后续 OOF 训练，先修复 GPU PyTorch 与驱动环境。

## 4. 生成本机 scene_v1 前置权重

Decision v2 的 11 维特征需要本机存在 `scene_v1`。正式配置默认是 CPU；GPU 电脑需要在 `artifacts/runs/` 制作一个本地临时配置，仅把设备改为 `cuda:0`，不修改 Git 跟踪的正式配置：

```powershell
New-Item -ItemType Directory -Force artifacts\\runs | Out-Null
Copy-Item scene_understanding\\configs\\scene_v1.yaml artifacts\\runs\\scene_v1_cuda.yaml
(Get-Content artifacts\\runs\\scene_v1_cuda.yaml -Raw) `
  -replace "device: cpu", "device: cuda:0" | `
  Set-Content artifacts\\runs\\scene_v1_cuda.yaml -Encoding utf8

& ".\\.venv\\Scripts\\python.exe" -m scene_understanding.train `
  --config artifacts\\runs\\scene_v1_cuda.yaml
```

成功标志：

```text
artifacts/models/scene/scene_v1/model.pth
artifacts/models/scene/scene_v1/training_report.json
```

场景模型训练使用固定 `train`，只在固定 `val` 选择最佳权重；不要读取 `test` 标签做调参。

## 5. 先生成 OOF dry-run 计划

以下命令不训练 YOLO、不需要读取图像、不会使用 `test`。它用于确认当前数据和冻结 manifest 可形成确定的三折 OOF 任务：

```powershell
& ".\\.venv\\Scripts\\python.exe" -m tools.run_decision_v2_experiment `
  --dataset artifacts\\yolo_dataset `
  --output artifacts\\runs\\decision_v2_oof `
  --device 0 `
  --dry-run
```

成功摘要必须包含：

```text
train_count: 540
val_count: 104
job_count: 8 jobs
test_used: false
```

完整、可审计的 fold 分配保存在 `artifacts/runs/decision_v2_oof/plan.json`。

## 6. 执行完整 Decision v2 OOF 实验

确认第 5 步结果后，在 CUDA GPU 上执行：

```powershell
& ".\\.venv\\Scripts\\python.exe" -m tools.run_decision_v2_experiment `
  --dataset artifacts\\yolo_dataset `
  --output artifacts\\runs\\decision_v2_oof `
  --device 0 `
  --epochs 10 `
  --execute
```

该命令依次执行：

1. 从 canonical `train` 形成三折 group OOF；每个 IR/SAR candidate 只用匹配传感器的训练图像。
2. 训练 6 个 cross-fitted Detector 和 2 个 full-train Detector；所有 YOLO 训练固定 `val=False`，使用最后 epoch 的 `last.pt`。
3. 生成覆盖全部 train/val 的 `detector_predictions.jsonl`，记录权重和 training manifest SHA256。
4. 基于图像、标签和预测构建 reward evidence，再训练 `decision_v2_candidate`。

正常输出位于：

```text
artifacts/runs/decision_v2_oof/
  plan.json
  detector_jobs/
  detector_models/
  detector_predictions.jsonl
  decision_v2_evidence.jsonl
  decision_v2_candidate/model.pth
  run_report.json
```

`run_report.json` 出现前，运行目录都是未完成实验，不应据此做结论。

## 7. 仅在固定 val 比较候选策略

```powershell
& ".\\.venv\\Scripts\\python.exe" -m tools.evaluate_decision_v2 `
  --dataset artifacts\\yolo_dataset `
  --run-root artifacts\\runs\\decision_v2_oof `
  --device cpu
```

结果为：

```text
artifacts/runs/decision_v2_oof/validation_comparison.csv
artifacts/runs/decision_v2_oof/validation_comparison.json
```

只按 `validation_comparison.json` 的 `status` 解释结果：

- `candidate_not_promoted`：candidate 的 val mAP50 没有严格高于规则策略，保持当前规则策略。
- `promotion_review_required`：candidate 的 val mAP50 严格更高，只表示可以提交负责人审阅；不会自动修改模型注册表、正式 Pipeline 或线上路由。

不要为了改变该结果再次使用 `test` 调整数据、阈值、epoch 或策略。

## 8. 常见问题

| 现象 | 处理方式 |
| --- | --- |
| `cuda: false` | 安装匹配 CUDA 的 GPU PyTorch，确认驱动和 `torch.cuda.is_available()`；不要在 CPU 上执行 `--execute`。 |
| 缺少 `scene_v1/model.pth` | 回到第 4 步，完成本机 scene_v1 训练。 |
| `SHA256 mismatch` | 停止实验，重新运行 `tools.bootstrap_local_data`；不要手工替换单个图片或 label。 |
| output already exists | 检查旧 run 是否需要保留。只有确认丢弃旧实验时才对同一路径使用 `--overwrite-artifacts`；该参数会删除指定 output 目录。 |
| OpenCV provider 冲突 | 卸载额外的 `opencv-python-headless`，再按第 1 步安装 `detection/requirements.txt`。 |
| 结果未出现 `run_report.json` | 视为未完成；保留日志，记录失败命令和报错，不要执行第 7 步。 |

## 9. 回传与 Git 边界

提交给负责人时，优先回传以下小型、可审计文件：

```text
artifacts/runs/decision_v2_oof/run_report.json
artifacts/runs/decision_v2_oof/validation_comparison.json
artifacts/runs/decision_v2_oof/validation_comparison.csv
```

以下内容不得提交到 GitHub：

- 受限原始数据目录；
- `artifacts/yolo_dataset/`；
- `*.pt`、`*.pth`、`*.onnx`、`*.om`；
- `artifacts/runs/` 下的训练缓存、模型和大型预测文件；
- `.venv/`、日志缓存或本机 CUDA 配置。

提交代码前执行 `git status --short`。若出现上述本机文件，停止提交并清理暂存区；只提交源代码、测试和必要的文档。
