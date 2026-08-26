# Tools：公共命令与数据发布流程

## 当前状态

`tools/` 提供数据审计、数据集生成、manifest 生成、训练环境门禁、项目收口 readiness，以及 reference Pipeline、local formal Pipeline 和 Demo 的公共 CLI。它们用于把数据工程和运行链路变成可重复执行、可由测试验收的命令。

公共命令可用不等于正式模型已训练或部署，更不等于比赛整链路已完成。`run_pipeline_v1` 与 `run_demo` 运行 Contracts v1 reference 基线；`run_formal_pipeline` 会校验本机已登记权重并装配 local formal Scene/Decision/IR/SAR Detector，`--runtime onnx` 可运行三类模型的 CPU ONNX Runtime 路径；`evaluate_strategy_ablation` 冻结 test 比较 `rule_decision_v1` 与 `decision_v1`，只输出结果且不在 test 上调参。它不声称官方增量、OM/ACL 或 Ascend 部署已经完成。

## 两种调用方式

下面 15 个公共工具都支持两种调用方式：从仓库根目录使用模块式 `python -m tools.<name>`，或使用脚本式 `python tools/<name>.py`。两者应调用同一个入口行为；路径示例可按本机受限数据位置替换。

| 工具 | 模块式 | 脚本式 |
| --- | --- | --- |
| `audit_dataset` | `python -m tools.audit_dataset D:/datasets/xa_raw --manifest artifacts/data_manifest.csv --report docs/label_check_report.md` | `python tools/audit_dataset.py D:/datasets/xa_raw --manifest artifacts/data_manifest.csv --report docs/label_check_report.md` |
| `bootstrap_local_data` | `python -m tools.bootstrap_local_data --source D:/datasets/xa_raw` | `python tools/bootstrap_local_data.py --source D:/datasets/xa_raw` |
| `build_incremental_manifest` | `python -m tools.build_incremental_manifest --input artifacts/yolo_dataset --output docs/incremental_split_manifest.csv` | `python tools/build_incremental_manifest.py --input artifacts/yolo_dataset --output docs/incremental_split_manifest.csv` |
| `build_scene_manifest` | `python -m tools.build_scene_manifest --input artifacts/yolo_dataset --output docs/scene_manifest.csv --process-version raw` | `python tools/build_scene_manifest.py --input artifacts/yolo_dataset --output docs/scene_manifest.csv --process-version raw` |
| `check_project_readiness` | `python -m tools.check_project_readiness --repo-root . --output artifacts/project_readiness.json` | `python tools/check_project_readiness.py --repo-root . --output artifacts/project_readiness.json` |
| `check_training_environment` | `python -m tools.check_training_environment` | `python tools/check_training_environment.py` |
| `make_processed_yolo_dataset` | `python -m tools.make_processed_yolo_dataset --input artifacts/yolo_dataset --output artifacts/yolo_processed_raw --mode raw` | `python tools/make_processed_yolo_dataset.py --input artifacts/yolo_dataset --output artifacts/yolo_processed_raw --mode raw` |
| `prepare_yolo_dataset` | `python -m tools.prepare_yolo_dataset --source D:/datasets/xa_raw --output artifacts/yolo_dataset --split-manifest docs/base_split_manifest.csv` | `python tools/prepare_yolo_dataset.py --source D:/datasets/xa_raw --output artifacts/yolo_dataset --split-manifest docs/base_split_manifest.csv` |
| `prepare_incremental_round` | `python -m tools.prepare_incremental_round --source D:/datasets/datasets_r2_inc_train --output artifacts/incremental_round_1` | `python tools/prepare_incremental_round.py --source D:/datasets/datasets_r2_inc_train --output artifacts/incremental_round_1` |
| `run_demo` | `python -m tools.run_demo --image D:/datasets/xa_raw/ir_r1_base_air_000001.png --classes D:/datasets/xa_raw/classes.txt` | `python tools/run_demo.py --image D:/datasets/xa_raw/ir_r1_base_air_000001.png --classes D:/datasets/xa_raw/classes.txt` |
| `evaluate_strategy_ablation` | `python -m tools.evaluate_strategy_ablation --dataset artifacts/yolo_dataset --output artifacts/runs/strategy_ablation_v1/strategy_ablation.csv --metrics docs/metrics/strategy_ablation_v1.json` | `python tools/evaluate_strategy_ablation.py --dataset artifacts/yolo_dataset --output artifacts/runs/strategy_ablation_v1/strategy_ablation.csv --metrics docs/metrics/strategy_ablation_v1.json` |
| `run_decision_v2_experiment` | `python -m tools.run_decision_v2_experiment --dataset artifacts/yolo_dataset --output artifacts/runs/decision_v2_oof --device 0 --dry-run` | `python tools/run_decision_v2_experiment.py --dataset artifacts/yolo_dataset --output artifacts/runs/decision_v2_oof --device 0 --dry-run` |
| `evaluate_decision_v2` | `python -m tools.evaluate_decision_v2 --dataset artifacts/yolo_dataset --run-root artifacts/runs/decision_v2_oof --device cpu` | `python tools/evaluate_decision_v2.py --dataset artifacts/yolo_dataset --run-root artifacts/runs/decision_v2_oof --device cpu` |
| `run_pipeline_v1` | `python -m tools.run_pipeline_v1 --image D:/datasets/xa_raw/ir_r1_base_air_000001.png --output-json artifacts/pipeline_result.json` | `python tools/run_pipeline_v1.py --image D:/datasets/xa_raw/ir_r1_base_air_000001.png --output-json artifacts/pipeline_result.json` |
| `run_formal_pipeline` | `python -m tools.run_formal_pipeline --image D:/datasets/xa_raw/ir_r1_base_air_000001.png --sensor IR --runtime pytorch --output-json artifacts/runs/formal_pipeline.json` | `python tools/run_formal_pipeline.py --image D:/datasets/xa_raw/ir_r1_base_air_000001.png --sensor IR --runtime pytorch --output-json artifacts/runs/formal_pipeline.json` |

先查看参数也可使用同样的两种调用方式，例如 `python -m tools.audit_dataset --help` 与 `python tools/audit_dataset.py --help`。

## 官方增量 Round 1

`prepare_incremental_round` 是官方 `datasets_r2_inc_train` 数据包的本机准备入口。它只读审计源目录，要求固定六类 ID `0..5`，并且只有在 IR/SAR 复制、标签过滤和 SHA256 校验全部完成后才发布 `artifacts/incremental_round_1/`。当前官方包预期有 140 张图片：IR 100、SAR 40。非空输出目录、畸形标签、数量不符、没有新类 4/5 的标签、源与输出目录重叠，都会被拒绝。

输出包含 `views/ir/incremental_manifest.csv` 和 `views/sar/incremental_manifest.csv`。每个 manifest 都使用可移植相对路径，并固定 `split=incremental`、`stage=incremental_round_1`；复制出的训练标签只保留新类 ID 4/5。该工具不创建测试集，也不声称已得到官方 mAP/KRR。

```powershell
# 将 source 替换为本机收到的官方增量数据包。
& .\.venv\Scripts\python.exe -m tools.prepare_incremental_round `
  --source "D:\path\to\datasets_r2_inc_train" `
  --output artifacts\incremental_round_1
```

## 训练环境门禁

在运行 `detection.train` 或 `incremental.train_incremental` 的真 YOLO 路径前，先执行：

```powershell
& .\.venv\Scripts\python.exe -m tools.check_training_environment
```

该工具探测 `torch`、`ultralytics`、OpenCV、OpenCV provider 冲突和 CUDA 可用性，并输出单个 JSON 对象。退出码 `0` 表示训练依赖可导入且 `cv2` provider 唯一；退出码 `2` 表示缺少依赖、依赖导入不完整或 OpenCV provider 冲突，输出会列出 `missing`。CUDA 为 `false` 不使门禁失败，但正式训练耗时必须记录为 CPU 环境。门禁通过不等于已有检测权重、完成 mAP50 评估或具备 310B 部署结果。仅需诊断时显式传入 `--report-only`，它不会因环境问题返回非零退出码。

## 错误接口

对入口层识别的类型化数据错误、配置错误和文件系统错误，公共 CLI 向 stdout JSON 输出一个 JSON 对象，并返回退出码 2。典型错误对象是：

```json
{"ok": false, "error": "具体错误信息"}
```

这类运行期错误的 stderr 为空且无 traceback，便于自动化只解析 stdout。`argparse` 自身的命令行语法错误仍遵循其标准帮助行为，不应与运行期类型化错误混为一谈。

入口层只捕获约定的 `AgentError`、`OSError`、`ValueError` 等类型，不用任意 Exception 包住整个程序并静默吞掉程序错误。事务内部为执行回滚或清理而捕获更广异常时，会在恢复状态后重新抛出，而不会把未知缺陷伪装成成功结果。

## Raw 与 bootstrap

Raw 数据发布由 `prepare_yolo_dataset` 的物化流程负责。旧输出可能来自依赖 hardlink 或直接覆盖的版本；当前策略是 `copy + verify`，禁止 hardlink 作为成功产物：

- 对源图像和 label 建立包含文件 identity、大小、修改时间和 SHA256 的 source snapshot，并在复制前后与完成元数据发布后复核。
- 新文件使用独立复制；已存在且内容一致的目标执行 verify；若发现目标仍与任一受限源文件共享 identity，则迁移为独立副本。
- 已存在但 hash 不匹配的目标会导致失败，不会被悄悄覆盖。
- 发布前后核对输出目录 identity、每个目标文件的 SHA256、图像和 label 的一一对应关系，以及每个 split 的精确文件集合。

成功元数据是 `split_manifest.json`、`split_manifest.csv` 和 `dataset.yaml`。流程先原子写入 JSON 与 CSV，再复核数据文件状态，然后写入 `dataset.yaml`；因此 `dataset.yaml` 是最后完成标记。完成前还会再次验证三份元数据的文件 identity、完整内容、字段、路径、计数和 hash。任一步失败都会使三份成功元数据无效，避免留下可被误判为成功的部分完成状态。

`bootstrap_local_data` 会核对冻结配置、canonical manifest、源数据审计结果和 hash，再调用上述 Raw 物化与验证。随后它先在临时文件中生成并读取验证 `scene_manifest` 和 `incremental_manifest`，再把两者作为成对事务发布。第二份发布或已发布结果验证失败时，事务会尝试成对回滚；正常回滚成功时，两份目标恢复到发布前状态，不留下混合代次。若回滚失败，命令会以错误结束，并报告或保留备份、恢复线索；此时 `scene_manifest` 与 `incremental_manifest` 均不得消费，负责人必须人工核对两个目标、备份和恢复线索，不能信任它们是同代成功结果。下游 manifest 失败也会使 Raw 的成功元数据失效。

## Processed 数据集

`make_processed_yolo_dataset` 的输出目录必须不存在或为空，并且不与输入重叠；文件目标、链接或 reparse point 也会在写入前被拒绝。非空目录属于调用错误，工具不会把调用者已有内容当作可覆盖空间。

生成过程在输出同级的临时 staging 目录内完成。staging 中执行图像处理、标签复制、源与目标 hash 核对、图像完整解码与尺寸核对、split 文件集合核对，以及 JSON、CSV、`dataset.yaml` 和报告之间的完整校验。源成员的 identity、hash 与尺寸也会在生成期间重复验证，避免输入在处理中被替换。

只有 staging 通过完整校验后，工具才以目录替换进行原子发布，并对已发布目录再次校验。若原输出是空目录，发布前会先备份该目录；发布失败时回滚并恢复原目录。若故障状态不能安全地直接恢复或清理，错误会保留并报告明确的 `.backup.*`、`.failed.*` 隔离路径或需要检查的目标路径，供负责人进行人工处理，不能把未验证目录当作成功产物。

## 负责人需要操作

1. 缺失 label 是错误；空 label 是合法零目标。每张图像必须有同 stem 的 `.txt` 文件，零目标样本应提交一个存在但内容为空的 label。
2. 不要预放训练文件到目标树，也不要用 hardlink、手工复制或非空目录绕过发布流程。让工具建立、验证并发布目标。
3. 只有 `dataset.yaml`、`split_manifest.json`、`split_manifest.csv` 三份元数据都存在，并且当前命令成功完成对数据文件与三份元数据的最终校验后，才允许下游消费；仅看到部分文件或旧的完成标记不够。
4. 自动化必须同时解析 stdout JSON 和进程返回码：成功要求 code 0；类型化运行期失败按 code 2 处理，并读取 JSON 的 `error` 或审计结果字段。不要依赖 stderr 或 traceback 判断这类错误。
5. `bootstrap_local_data` 返回失败时，不要继续消费 Raw、scene 或 incremental 产物；先根据 JSON 错误修复源数据、路径或发布故障，再从公共命令重新执行。

## 验收

从仓库根目录运行：

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_tool_entrypoints.py tests/test_dataset_split.py tests/test_data_bootstrap.py tests/test_data_engineering_manifests.py
```

其中 `tests/test_tool_entrypoints.py` 验证两种入口方式和类型化错误接口，`tests/test_dataset_split.py` 验证 Raw 复制与成功元数据，`tests/test_data_bootstrap.py` 验证 bootstrap 和成对事务，`tests/test_data_engineering_manifests.py` 验证 Processed staging、校验、发布与恢复行为。
