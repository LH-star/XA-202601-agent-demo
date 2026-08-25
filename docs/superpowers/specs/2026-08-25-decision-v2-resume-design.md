# Decision v2 预测恢复模式设计

## 目标

当 detector OOF 八个训练任务已经完成、但 reward evidence 或 Decision v2 候选训练失败时，允许从同一运行目录中的已冻结预测继续执行，避免使用 `--overwrite-artifacts` 删除 GPU 成果并重新训练。

## CLI

`tools.run_decision_v2_experiment` 新增与 `--dry-run`、`--execute` 互斥的：

```text
--resume-from-predictions
```

恢复模式继续使用原命令的 `--dataset`、`--manifest`、`--output`、`--fold-count` 和 `--seed`。它不运行 Ultralytics、不要求 CUDA，也不使用 `--device` 或 `--epochs`。`--resume-from-predictions` 与 `--overwrite-artifacts` 同时出现时立即失败。

## 输入边界

恢复模式只从指定输出目录读取：

```text
plan.json
detector_predictions.jsonl
detector_jobs/<job_id>/training_manifest.csv
detector_models/<job_id>/weights/last.pt
```

程序根据当前 manifest、seed 和 fold-count 在临时目录重建期望 OOF 计划，将临时输出路径归一为原运行目录后，与既有 `plan.json` 做递归类型严格比较。重复 JSON 键、manifest SHA256、train/val 文件集合、fold、八个 job、候选 ID 或 `test_used` 任一不一致都必须停止。

恢复入口先把每条预测的 split、source、fold 和双候选 provenance 与重建计划逐项绑定，并把 provenance 中的模型与训练清单 SHA256 同实际 job 制品对齐；随后再交给现有 `build_reward_evidence` 验证 canonical 图像和标签哈希、train/val 完整覆盖、无 test 以及预测数值。计划、预测和下游输出不接受符号链接，下游已有硬链接输出也会在写入前拒绝。恢复入口不提供可绕开固定文件名或校验的参数。

## 输出流程

校验通过后按原正式链路执行：

1. 从 `detector_predictions.jsonl` 重建 `decision_v2_evidence.jsonl`；
2. 在运行目录生成 `decision_v2_candidate.yaml`；
3. 调用现有 `train_decision_v2` 训练候选；
4. 仅在全部步骤成功后写入 `run_report.json`。

恢复模式不会修改 detector job、模型权重、预测文件、canonical 数据集或 manifest。已有 Decision 候选输出仍由训练器的非覆盖规则保护，不静默覆盖半成品。

## 错误处理

- 输出目录、`plan.json` 或预测文件缺失：失败；
- `plan.json` 不是严格 JSON 或与当前参数重建的计划不一致：失败；
- detector job 训练清单、`last.pt` 或其 provenance 对不上：失败；
- 预测覆盖、哈希或 provenance 不合法：失败；
- 固定输入或输出使用符号链接，或待写输出是硬链接：失败；
- 与 `--overwrite-artifacts` 同时使用：失败；
- evidence 或候选训练失败：不写成功 `run_report.json`。

## 测试

- 已有完整预测时跳过 YOLO 并成功产出 evidence、候选权重和 run report；
- 缺少预测文件时失败；
- 既有计划被修改或调用参数不一致时失败；
- 计划出现类型漂移或重复 JSON 键时失败；
- fold、模型 ID、模型版本或 provenance SHA256 与 job 制品不一致时失败；
- 输入符号链接和可能改写预测的输出硬链接在写入前失败；
- resume 与 overwrite 同时使用时失败；
- CLI 输出能报告恢复后的 run report；
- 相关测试、全量 pytest 和 `git diff --check` 通过。

## 非目标

- 不恢复单个未完成的 detector OOF job；
- 不接受任意外部预测文件；
- 不自动覆盖已有候选权重；
- 不修改原始 R1/R2 数据；
- 不处理 ONNX、OM 或昇腾部署。
