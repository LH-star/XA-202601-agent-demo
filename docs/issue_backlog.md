# XA-202601 第 1–4 周可领取任务清单

本文档把六人分工拆成可独立领取、可验收、可通过 PR 合入 `develop` 的任务。每个任务对应一个短生命周期分支和一个 PR。字段、Protocol 和迁移规则只以 [模块契约](module_contracts.md) 为准，本清单不重复定义接口。

## 1. 领取规则

1. 在任务表中确认状态为“可领取”或由负责人指派；
2. 在 Issue 留言负责人、预计完成日期和依赖；
3. 从最新 `develop` 创建 `feat/<module>-<task>`；
4. 一个分支只实现一个 Issue；
5. PR 目标固定为 `develop`；
6. 产物权重、原始数据和 `runs/` 不提交 Git，只提交配置、摘要、报告和复现命令。

状态定义：

- `已完成`：仓库已有可验证实现；
- `进行中`：已有部分实现，仍需补齐验收；
- `可领取`：尚未开始或没有完整交付；
- `依赖阻塞`：等待明确上游产物，但可以先实现契约 Mock。

## 2. 第 1 周：冻结接口、数据清单和最小 baseline

目标：所有岗位知道输入输出，数据清单冻结，CPU MVP 链路可运行。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W1-S1-01` | 同学 1 | 冻结公共契约和错误语义 | 无 | `docs/module_contracts.md`、契约变更流程 | `python -m pytest -q tests/test_contracts.py tests/test_errors.py` | 进行中 |
| `W1-S2-01` | 同学 2 | 生成原始数据审计清单 | 原始数据、classes.txt | `artifacts/data_manifest.csv`、`docs/label_check_report.md` | 750 图、750 标签、2957 框、无 fatal issue | 已完成 |
| `W1-S3-01` | 同学 3 | 场景与质量接口 baseline | 场景 manifest、公共契约 | Scene/Quality Mock 与 baseline 调用 | 单图返回合法 SceneResult 和 QualityResult | 进行中 |
| `W1-S4-01` | 同学 4 | YOLO 最小训练和推理链路 | raw dataset.yaml | smoke 权重、配置、`DetectionResult` 示例 | 一轮训练完成，权重可被 `YoloDetector` 加载 | 已完成 |
| `W1-S5-01` | 同学 5 | 冻结 base/incremental 数据协议 | incremental manifest | stage、版本和指标字段定义 | base_train/base_val/base_test 均可读取 | 进行中 |
| `W1-S6-01` | 同学 6 | ONNX Runtime 环境和接口调研 | 同学 4 模型导出规范草案 | `deployment/export_onnx_spec.md` | 写明输入名、shape、dtype、opset、输出 | 可领取 |

推荐分支：

```text
docs/contracts-v1
feat/data-audit
feat/scene-quality-baseline
feat/detection-smoke
docs/incremental-protocol
docs/onnx-export-spec
```

## 3. 第 2 周：冻结 split，形成三个真实模型入口

目标：数据 split 不再随意变化；Scene、IR Detector、SAR Detector 和 Replay baseline 都有可运行入口。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W2-S1-01` | 同学 1 | 完成 CPU Pipeline v1 | W1-S1-01、各模块 Mock | Pipeline Controller、trace_id、结构化结果 | `python -m tools.run_demo ...` 成功并生成 JSON/图像 | 进行中 |
| `W2-S2-01` | 同学 2 | 冻结防泄漏划分和 YOLO Dataset | W1-S2-01 | split manifest、dataset.yaml、SHA256 | train/val/test=540/104/106，group 无交叉 | 已完成 |
| `W2-S3-01` | 同学 3 | 训练四类场景分类 baseline | W1-S3-01、W2-S2-01 | 模型、config、混淆矩阵、Macro-F1 | 独立 test split 评估，按 sensor×scene 报告 | 可领取 |
| `W2-S4-01` | 同学 4 | 训练 `det_ir` baseline | W2-S2-01 | det_ir 权重、config、IR mAP 表 | IR test 指标和复现命令完整 | 可领取 |
| `W2-S4-02` | 同学 4 | 训练 `det_sar` baseline | W2-S2-01 | det_sar 权重、config、SAR mAP 表 | SAR test 指标和复现命令完整 | 可领取 |
| `W2-S5-01` | 同学 5 | Replay baseline | W1-S5-01、基础检测器 | replay_buffer、训练入口、版本记录 | 输出 old mAP before/after、KRR、New-mAP | 依赖阻塞 |
| `W2-S6-01` | 同学 6 | ONNX 检查脚本 | W1-S6-01、检测 ONNX 样例 | `deployment/check_onnx.py` | ONNX 可加载并打印输入输出 schema | 依赖阻塞 |

## 4. 第 3 周：决策、独立增强、增量蒸馏和部署 backend

目标：把“场景认知→任务决策→检测器路由”变成独立模型链路，补齐端到端 backend。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W3-S1-01` | 同学 1 | 集成 Scene/Quality/Strategy/Detection | W2-S1-01、W2-S3-01、W2-S4-01/02 | Pipeline v2、fallback、阶段日志 | 契约测试与端到端测试通过 | 可领取 |
| `W3-S2-01` | 同学 2 | IR/SAR 独立增强候选与 excluded 清单 | W2-S2-01 | 增强报告、`excluded_samples.csv` | 标签 hash 不变，增强参数可追溯 | 进行中 |
| `W3-S3-01` | 同学 3 | Decision Model v1 | W2-S3-01、检测接口 | StrategyResult、策略配置、fallback | IR/SAR 正确路由，阈值范围合法 | 可领取 |
| `W3-S3-02` | 同学 3 | 固定策略 vs 决策策略消融 | W3-S3-01、W2-S4-01/02 | `docs/strategy_ablation.csv` | 同一 test split、同检测权重完成对比 | 依赖阻塞 |
| `W3-S4-01` | 同学 4 | 统一后处理与可视化 | W2-S4-01/02 | NMS、坐标恢复、可视化样例 | 输出原图 `xyxy_pixels`，类别顺序正确 | 可领取 |
| `W3-S5-01` | 同学 5 | Replay + KD | W2-S5-01 | distillation、候选版本和消融表 | 与 Replay-only 使用同一增量轮次比较 | 依赖阻塞 |
| `W3-S6-01` | 同学 6 | CPU backend 与全链路 Timer | W2-S6-01、W3-S1-01 | CPU backend、timer、benchmark | 分阶段耗时之和与总耗时口径一致 | 依赖阻塞 |

## 5. 第 4 周：第一阶段报告和接口冻结

目标：形成可答辩的第一版闭环、实验表、部署准备说明和下一阶段风险清单。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W4-S1-01` | 同学 1 | 集成报告和演示脚本 v1 | W3 全链路任务 | `docs/integration_report.md`、演示步骤 | 新环境按文档完成一次 CPU 运行 | 可领取 |
| `W4-S2-01` | 同学 2 | 数据资源说明 v1 | W3-S2-01 | 数据来源、审计、划分、增强和限制 | 任意样本可追溯到源、split 和处理版本 | 可领取 |
| `W4-S3-01` | 同学 3 | 场景与决策实验报告 v1 | W3-S3-02 | 分类指标、质量示例、策略消融 | 不把无标签气象条件当监督类别 | 依赖阻塞 |
| `W4-S4-01` | 同学 4 | IR/SAR mAP 报告 v1 | W3-S4-01 | det_ir/det_sar 指标、配置和可视化 | raw 与候选处理使用同一 split | 依赖阻塞 |
| `W4-S5-01` | 同学 5 | New-mAP/KRR 报告 v1 | W3-S5-01 | Replay/KD 对比和版本决策 | 每轮指标和晋级原因完整 | 依赖阻塞 |
| `W4-S6-01` | 同学 6 | 部署准备报告 v1 | W3-S6-01 | ONNX 检查、CPU benchmark、ATC 模板 | CPU 数据和 310B 实测声明严格区分 | 依赖阻塞 |

## 6. 第 4 周阶段验收

必须同时满足：

```text
[ ] data/split/classes 已冻结并可追溯
[ ] SceneResult、QualityResult、StrategyResult、DetectionResult 已串通
[ ] det_ir 和 det_sar 有独立指标或明确未完成原因
[ ] Replay baseline 至少有一轮可复现实验
[ ] CPU backend 输出完整阶段耗时和端到端 FPS
[ ] pytest 全量通过
[ ] 所有模块 README 与真实实现状态一致
[ ] develop 可由单一命令完成演示
```

阶段验收完成后，由同学 1 发起 `develop -> master` PR；未通过验收时继续在 `develop` 修复，不直接向 `master` 提交。
