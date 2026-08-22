# Official Incremental Round 1 Design

## Goal

将组委会发布的 `datasets_r2_inc_train` 接入 XA-202601 的增量学习流程：在不修改原始数据、不读取 base 数据训练、不使用未知 test 的前提下，为 IR 与 SAR 两条基础检测器分别准备可审计、可复现的 `incremental_round_1` 输入。

## Verified Official Facts

- 原始数据根目录（本机受限路径）：`D:\Documents\LH\PyTorch\datasets_r2_inc_train\datasets_r2_inc_train`。
- 140 张 PNG、140 个 YOLO 标签、1006 个框，尺寸均为 640x512；审计没有坏图、缺标签、空标签、类别越界、bbox 越界或精确重复图。
- IR 100 张，SAR 40 张；场景为 sea 70、urban 35、forest 35。
- 官方 `classes.txt` 的稳定顺序为：`0 soldier`、`1 small_aircraft`、`2 warship`、`3 tank`、`4 patrol_boat`、`5 armored_vehicle`。
- 本轮标签包含旧类 2/3 和新类 4/5；新类框数为 patrol_boat 419、armored_vehicle 452。

## Architecture

新增一个独立的 official-round 准备工具，而不是复用 base split 生成器。它读取官方数据目录和官方 `classes.txt`，先完成严格审计，再将原始样本按传感器 materialize 为本机 `artifacts/` 中的训练视图。每个视图使用 portable manifest：`split=incremental`、`stage=incremental_round_1`，并记录图片、标签和 classes 文件哈希。

增量训练继续使用既有 `incremental.train_incremental` 与 `incremental.data_config.build_proxy_data_yaml`：IR 输入绑定 `det_ir_v1` 基础权重，SAR 输入绑定 `det_sar_v1` 基础权重。训练视图只保留新类别 4/5 的标签；同图出现的旧类 2/3 仅从 artifact 副本标签移除，原始标签永不修改。两条候选模型分别输出，不能合并为单一跨模态检测器。

## Outputs

工具默认仅在指定 `artifacts/incremental_round_1/` 目录写入：

- `audit/data_manifest.csv` 与 `audit/label_check_report.md`；
- `incremental_manifest.csv`，覆盖全部 140 张官方训练样本；
- `ir/incremental_manifest.csv`（100 行）与 `sar/incremental_manifest.csv`（40 行）；
- 每个传感器的独立 images/labels 训练视图、`source_snapshot.json` 与 `prepared_report.json`。

所有 manifest 采用相对路径，路径相对于 manifest 自身解析。数据目录、复制出的图像、权重、运行日志和评估结果都保持在 `artifacts/`，不得提交 Git。

## Configuration And Training Boundary

提供两个正式配置：`official_round_1_ir.yaml` 和 `official_round_1_sar.yaml`。二者都声明：

- `stage_filter: [incremental_round_1]`；
- `new_class_ids: [4, 5]`、`old_class_ids: [0, 1, 2, 3]`；
- `classes_path` 必须指向 materialized 官方 `classes.txt`；
- 对应 `det_ir_v1` 或 `det_sar_v1` 的基础 checkpoint、输出路径和模型版本；
- 固定随机种子 20260705。

本次交付实现数据准备、配置和 `--dry-run`。正式训练只在 CUDA 环境中执行；只有组委会最终测试集到位后，才计算并登记 New-mAP50、KRR 和晋级结论。训练、选权重和调参严禁读取 base 图片/标签或未来测试标签。

## Errors And Validation

准备工具在发布任何完成标记前验证：官方类别前四项与 canonical base classes 完全一致、类别 ID 连续为 0..5、所有标签只含 2..5、每个图像/标签同名、IR/SAR 解析有效、原始与副本 SHA256 对应、两个模态视图分别为 100/40 行。任一失败应退出且不留下混合完成状态。

训练 dry-run 应拒绝：base stage、混合传感器 manifest、错误的 detector_id、重映射 classes、缺失或哈希不一致的输入。它只校验数据与配置，不写权重也不启动 YOLO。

## Testing

测试使用临时 toy YOLO 数据集，不提交或依赖官方受限数据。覆盖官方类别兼容性、140/100/40 的成功路径摘要、相对路径、label 过滤、原始数据不写入、错误阶段/类别/传感器/哈希和配置路由。真实官方数据的审计与 dry-run 是本机验收命令，结果仅保留在 `artifacts/`。
