# XA-202601 时变场景快速学习智能体

XA-202601 是按六个技术岗位设计的 Python 单仓库项目，目标是在 IR/SAR 图像上形成可审计、可替换、可部署准备的智能体闭环。当前进入单人开发模式：历史岗位边界保留为模块责任边界，后续工作按数据、检测、场景、决策、集成、增量和部署的依赖顺序推进，以本仓库 Contracts v1 和真实数据审计结果为技术边界。

## 在线与离线双链路

2026-09-14 旧类保持修复：当前七份 OM 已能离线运行，但不是比赛得分保底版。固定 106 张本地 R1 留出集的 AUTO 全链路复核中，基础模型旧类 mAP50 为 0.722106，六类 score-sprint 候选旧类 mAP50/KRR 均为 0；R2 validation 回传指标也已显示旧类 AP 为 0。训练代码现已保留指定 R2 中 0-5 类全部合法标注，并在原特征蒸馏之外直接约束教师旧类分类输出；候选筛选也不再以高 New-mAP 放行零旧类 AP。代码与 CPU 小型链路已经验证，新的合格权重尚未生成，下一步是两模态短程 GPU 复训和固定 R2 validation。详见 [当前任务与诊断](docs/issue_backlog.md#2026-09-13-旧类保持阻断与修复顺序)。

2026-09-14 双检测器救援路径已在代码中实现：增量状态可显式绑定基础四类 IR/SAR OM 与现有六类候选 OM，按 `0-3`/`4-5` 类分区融合，并由 `configs/competition_acceptance_v4.yaml` 固定版本、SHA256、阈值和三组输出角色。该路径尚未替代板端保底包；必须在 310B 上完成三组全量输出、旧/新类存在性、身份一致性和 FPS 验收后，才可选择它。官方 New-mAP50 与 KRR 仍只能由组委会脚本给出。

此前 0.780672/0.781542 是显式给定模态的检测器 ONNX/OM 比对，不是 AUTO 全流程结果；SAR 23 张子集 0.510011/0.494426 仍为转换风险。以上均非官方测试成绩，R1 留出集只用于事后诊断，不参与增量训练或候选排序。当前冻结配置 `configs/competition_acceptance_v3.yaml` 和 [部署入口](deployment/README.md#工程保底包与三组运行入口) 保留为可复现工程快照，不自动晋级或替换板端模型。

在线不等于联网。在线表示系统收到单帧或连续 IR/SAR 图像后的实时推理过程；离线表示数据准备、模型训练、评估和模型晋级过程。在线链路通常没有真实标签，不能在推理时读取 test 标签或临时训练模型。

项目分为离线数据工程链路和在线推理链路，两者通过固定数据版本、模型版本和 Contracts v1 衔接：

```text
离线数据工程链路：
原始 IR/SAR + YOLO 标签
-> 审计与清洗 -> 固定 split -> raw/候选处理版本
-> YOLO 数据集与 manifest -> 各岗位训练、评估和模型交付

在线推理链路：
IR/SAR 帧 -> Preprocessor
-> SceneAnalyzer + QualityEstimator
-> DecisionEngine -> DetectorRouter -> Detector
-> IncrementalSelector -> Deployment 计时/昇腾硬件输出
```

| 对比项 | 离线链路 | 在线链路 |
| --- | --- | --- |
| 主要输入 | 批量图像、YOLO 标签、classes、manifest | 单帧或连续 IR/SAR 图像 |
| 是否使用真实标签 | 训练和评估阶段按固定 split 使用 | 不使用真实标签 |
| 主要工作 | 审计、划分、增强、训练、评估、模型登记 | 场景识别、质量评估、决策、预处理、检测、候选选择 |
| 时间要求 | 可运行分钟或小时，强调可复现 | 逐帧运行，强调延迟、稳定和 fallback |
| 主要输出 | 数据版本、模型权重、配置、指标与报告 | `PipelineResult`、检测结果、warning 和阶段耗时 |
| 模型更新 | 允许训练候选模型并离线验收 | 只加载已登记和已验收模型，不边推理边训练 |

`IncrementalEvaluator` 用于离线比较基础模型和候选增量模型，不放进逐帧在线推理链路。Pipeline 只负责编排和追踪，不替代各岗位的模型算法。

IR 与 SAR 是独立模态数据，本次比赛不强制多模态融合；项目按模态独立建模和评估，不假设空间配准，也不强行做特征融合或同步增强。比赛检测计分口径为 `mAP50`，`mAP50-95` 只作为辅助诊断指标。

## 团队本地数据初始化

Git pull 不会分发受限图片，也不会包含被忽略的 `artifacts/`。每位成员拿到相同的 750 样本原始数据后，先在仓库根目录运行：

```powershell
& ".\.venv\Scripts\python.exe" -m tools.bootstrap_local_data `
  --source "D:\path\to\datasets_r1_base_train"
```

工具读取 [标准划分](docs/base_split_manifest.csv) 和 `configs/data_split_v1.yaml`，逐样本验证 SHA256，并在本机生成固定的 `base_split_v1`：train/val/test=`540/104/106`。普通成员不得自行选择 seed；`seed=20260705` 与 `group_span=10` 只记录 canonical split 的来源，由同学 2 维护。

成功后，同学 3 使用 `docs/scene_manifest.csv`，同学 4 使用 `artifacts/yolo_dataset/dataset.yaml`，同学 5 使用 `docs/incremental_split_manifest.csv`。tracked manifest 使用相对于自身文件的路径，因此仓库安装目录可以不同；若原始图像或标签哈希不一致，初始化会立即失败。

## 公共运行与验收入口

下面的命令分别验证公共代码、训练环境、固定数据划分、reference 链路、本地正式模型链路和冻结策略评估。命令中的示例路径必须替换为本机实际路径；正式模型命令需要本机已生成的权重与 ONNX 制品。

```powershell
# 仓库收口门禁；不需要私有权重，成功时只保留两个外部阻塞项
& ".\.venv\Scripts\python.exe" -m tools.check_project_readiness `
  --repo-root . `
  --output artifacts\project_readiness.json

# 公共契约、数据工具和集成测试
& ".\.venv\Scripts\python.exe" -m pytest -q

# 目标检测训练环境门禁；缺少依赖时输出 JSON 并以退出码 2 结束
& ".\.venv\Scripts\python.exe" -m tools.check_training_environment

# 固定 base_split_v1；替换为本机受限原始数据目录
& ".\.venv\Scripts\python.exe" -m tools.bootstrap_local_data `
  --source "D:\path\to\datasets_r1_base_train"

# 单帧 Contracts v1 reference Pipeline；替换为本机 IR 或 SAR 图像
& ".\.venv\Scripts\python.exe" -m tools.run_pipeline_v1 `
  --image "D:\path\to\one_ir_or_sar_image.png"

# 单帧本地正式组件链路；必须显式提供可信传感器类型
& ".\.venv\Scripts\python.exe" -m tools.run_formal_pipeline `
  --image "D:\path\to\one_ir_or_sar_image.png" `
  --sensor IR `
  --output-json artifacts\runs\formal_pipeline.json

# CPU hybrid：scene/decision 使用 ONNX Runtime，IR/SAR Detector 仍为 PyTorch；不代表全 ONNX 或 Ascend
& ".\.venv\Scripts\python.exe" -m tools.run_formal_pipeline `
  --image "D:\path\to\one_ir_or_sar_image.png" `
  --sensor IR `
  --runtime hybrid_onnx `
  --output-json artifacts\runs\formal_pipeline_hybrid.json

# CPU 全 ONNX：scene/decision/IR-SAR Detector 都使用 ONNX Runtime；不代表 OM、ACL 或 Ascend
& ".\.venv\Scripts\python.exe" -m tools.run_formal_pipeline `
  --image "D:\path\to\one_ir_or_sar_image.png" `
  --sensor IR `
  --runtime onnx `
  --output-json artifacts\runs\formal_pipeline_onnx.json

# 同一 test、同一组正式检测权重下比较规则与学习路由；仅评估，不在 test 上调参
& ".\.venv\Scripts\python.exe" -m tools.evaluate_strategy_ablation `
  --dataset artifacts\yolo_dataset `
  --output artifacts\runs\strategy_ablation_v1\strategy_ablation.csv `
  --metrics docs\metrics\strategy_ablation_v1.json
```

readiness 成功时状态为 `ready_except_external_blockers`。当前只允许存在两个外部阻塞 ID：`official_incremental_evaluation`（等待官方增量测试集的 New-mAP50/KRR）和 `competition_submission_bundle`（等待官方指标与隐藏测试输入后生成最终比赛包）。`docs/metrics/ascend_auto_v7.json` 的 `candidate_auto_pipeline_verified` 已记录真实 Ascend310B4 上的匿名 AUTO 模态路由、六类别候选检测器与完整写结果基准；其他内部 gate 失败都属于仓库问题，不能归入这两项。

训练环境门禁成功只证明本机可导入训练依赖，不替代模型训练与评估。reference Pipeline 命令只证明数据对象、场景/质量/决策 reference、路由、检测 reference、候选选择、计时和最终 JSON 可以按统一接口串通。`run_formal_pipeline` 会先校验 registry SHA256，再实际装配 `scene_v1`、`decision_v1`、`det_ir_v1`、`det_sar_v1`；默认是 `cpu_pytorch`，`--runtime hybrid_onnx` 仅把 Scene/Decision 切换为 CPU ONNX Runtime，`--runtime onnx` 则将三类正式模型都切换为 `ONNX Runtime CPU`。`strategy_ablation_v1` 已在同一 test、同一权重下完成，规则 `rule_decision_v1` 的本地 mAP50 为 `0.720158`，学习 `decision_v1` 为 `0.704986`。因此学习策略不晋级，也不在 test 上调参。所有 CPU 路径都不证明官方增量 New-mAP/KRR 或 Ascend FPS。本地正式 Pipeline smoke 见 [PyTorch 链路记录](docs/metrics/pipeline_formal_v1_smoke.json)、[hybrid ONNX 链路记录](docs/metrics/pipeline_hybrid_onnx_v1_smoke.json) 与 [全 ONNX 链路记录](docs/metrics/pipeline_onnx_v1_smoke.json)。各岗位的正式验收命令和交付物见 [模块接口契约](docs/module_contracts.md) 与 [任务清单](docs/issue_backlog.md)。

GPU 电脑产生的 Decision v2 或 R2 Round 1 结果统一使用 `python -m tools.gpu_handoff pack` 生成私有交接包，负责人使用 `python -m tools.gpu_handoff verify` 校验并导入。完整操作手册只通过受限渠道分发，不进入 Git；权重、原始数据、训练输出和交接 ZIP 同样不得提交。

R2 候选冲分不是新的训练数据路线：只允许官方 `datasets_r2_inc_train` 的 `incremental_round_1` validation 指标决定 C0/C1/C2 的晋级，工具会拒绝 R1/base/test 指标。GPU 执行与回传字段见 [R2 增量模型冲分 GPU 操作单](docs/GPU_INCREMENTAL_SCORE_SPRINT.md)，选择结果仍需等待官方 New-mAP50/KRR 才能晋级。

2026-08-26 已完成 GPU 回传验收。Decision v2 候选可加载，但固定 val mAP50 为 `0.764958`，低于规则策略的 `0.769308`，因此不晋级，详见 [Decision v2 回传验收](docs/metrics/decision_v2_gpu_handoff.json)。增量首轮候选因新类别 bias 未继承旧类别负先验而打满 `max_det=300`，已保留为失败证据；PR #59 修复后，重训候选已通过 140 张 R2 训练图的饱和扫描，IR 每图 5–10 框、SAR 每图 3–10 框，饱和图均为 0。该结果只解除实现门禁，候选仍不进入 registry 或 Pipeline，等待官方增量测试集计算 New-mAP50/KRR，详见 [Round 1 回传验收](docs/metrics/incremental_round_1_gpu_handoff.json)。

已经激活 `.venv` 时，reference 入口是 `python -m tools.run_pipeline_v1 --image "D:\path\to\one_ir_or_sar_image.png"`；本地正式入口是 `python -m tools.run_formal_pipeline --image "D:\path\to\one_ir_or_sar_image.png" --sensor IR`。

## 模块作用与当前状态

仓库统一使用四种状态描述，避免把可运行代码等同于正式比赛能力：

- **正式基础**：持续使用的契约、数据工程、适配层和编排逻辑，不因模型替换而删除。
- **reference**：仅用于接口联调、CI、Demo 或消融基线，不代表比赛精度或设备性能。
- **本地正式模型**：有真实权重、固定数据评估、哈希与 CPU 对齐证据；在尚未被正式 Pipeline 装配或硬件验收前，不宣称整链路比赛交付。
- **正式模型**：由岗位负责人训练、评估、登记版本并通过 Pipeline 集成验收的实现。
- **待实现**：只有接口、说明或占位结构，尚无可验证实现。

| 区域 | 主要作用 | 当前状态 | 负责人 |
| --- | --- | --- | --- |
| `common/` | 公共 Contract、Protocol、异常和安全序列化 | **正式基础**：Contracts v1 已稳定并有契约、Schema、序列化测试 | 同学 1 |
| `data_pipeline/` | 数据审计、固定划分、YOLO 导出、增强候选和 Dataset | **正式基础**：数据工程 v1、canonical split 和可移植 bootstrap 已完成 | 同学 2 |
| `scene_understanding/` | 场景识别与传感器信息输出 | **本地正式模型 + reference**：`scene_v1` 已有冻结 test、PT/ONNX、SHA256 与 CPU ONNX Runtime 对齐，可由 formal Pipeline 的 PyTorch、hybrid 或全 ONNX 路径调用；reference 保留给 CI/Demo | 同学 3 |
| `decision/` | 图像质量评估和检测策略生成 | **本地正式模型 + reference fallback**：`decision_v1` 已有 train/val 路由权重、PT/ONNX、SHA256 与 CPU ONNX Runtime 对齐，可由 formal Pipeline 的 PyTorch、hybrid 或全 ONNX 路径调用；`strategy_ablation_v1` 显示它低于 `rule_decision_v1`，所以不晋级且不在 test 上调参 | 同学 3 |
| `detection/` | IR/SAR 检测、后处理、坐标恢复和 ONNX 交接 | **本地正式检测已交付**：`det_ir_v1`、`det_sar_v1` 已有冻结 test、PT/ONNX、SHA256、CPU ONNX Runtime 对齐和最终结果坐标恢复，可由 formal Pipeline 的全 ONNX 路径实际调用；亮区检测器仍仅供 reference fallback/联调 | 同学 4 |
| `incremental/` | 在线候选选择和离线增量训练/评估 | **GPU 重训候选等待官方评估**：Selector、无旧基础样本类别增量门禁、KD/LwF 和 Evaluator 已有；修复后的 IR/SAR 候选通过交接校验和 140 图饱和扫描，但尚无官方 New-mAP50/KRR，不登记、不接入正式 Pipeline | 同学 5 |
| `pipeline/` | 跨模块编排、路由、fallback、计时和最终 JSON | **正式基础 + Ascend AUTO 候选链路已验证**：V1 编排、SHA 校验、可解释质量估计、metadata-only 在线选择和 `cpu_pytorch` / `hybrid_onnx` / `onnx` formal 入口已完成；匿名输入已由 `sensor_v1` 在真实 Ascend310B4 ACL Pipeline 路由到 IR/SAR 六类别候选检测器，候选晋级仍等待官方评估 | 同学 1 |
| `deployment/` | ONNX/OM、CANN/ACL、昇腾推理和性能评测 | **实机技术验收完成**：基础四模型和六类别 IR/SAR 候选均已完成 OM、ACL 与正式 Pipeline；匿名 AUTO 的完整磁盘读图到结果写出基准为 `9.76 FPS`（10 warmup、30 次测量），候选不因设备通过而晋级 | 同学 6 |
| `tools/` | 数据命令、训练环境门禁和 Pipeline/Demo CLI | **可用**：`check_project_readiness` 汇总收口 gate，`run_pipeline_v1` 为 reference，`run_formal_pipeline` 装配本地正式模型，`evaluate_strategy_ablation` 输出冻结 test 的策略对比 | 同学 1、2 |
| `configs/` | 模型资源、后端和数据版本登记 | **部分正式**：`scene_v1`、`decision_v1`、IR/SAR 检测器及其 CPU ONNX 资源已登记并可被 formal Pipeline 校验；真实 310B OM 保持为板端受限资产，技术证据写入 `ascend_auto_v7`，未晋级候选不登记为正式版本 | 同学 1 与模型负责人 |
| `schemas/` | Contracts v1 JSON Schema | **正式基础**：已定义并测试 | 同学 1 |
| `tests/` | 契约、数据、模块和端到端回归测试 | **正式基础**：当前全量测试通过 | 全体，集成由同学 1 维护 |
| `datasets_r1_base_train/` | 受限原始数据源 | **只读资产**：不提交、不修改 | 同学 2 管理使用规则 |

PR2 已完成参考运行时迁移：可处理单张真实图像并输出标准 V1 JSON。两份独立检测器、场景模型和 `decision_v1` 已完成本地正式交付，并通过 formal Pipeline 在真实 IR/SAR 单帧上实际执行。基础四模型已完成真实 Ascend310B4 的 ONNX→OM、ACL 适配、端到端单帧链路与 warm benchmark：IR `14.94 FPS`、SAR `15.14 FPS`。`sensor_v1` 和两份六类别 Round 1 候选也已完成真实板端的匿名 AUTO 路由、OM/ACL 语义验收和完整磁盘读图到结果写出基准：`9.76 FPS`（10 次 warmup、30 次测量、两张匿名 smoke 图循环）。这证明可运行的设备技术链路，不代表隐藏测试检测 mAP 或候选晋级。`strategy_ablation_v1` 与 Decision v2 固定 val 比较均未超过 `rule_decision_v1`，故保留规则策略为当前性能基准并且不在 test 上调参。官方类别增量重训候选已通过实现、饱和与设备技术门禁，等待官方 New-mAP50/KRR 后才可晋级。

## 模块交接速查

这张表用于第一次定位接口；字段、错误语义、资源交付和完整验收命令以 [模块接口契约](docs/module_contracts.md) 为准。[任务清单](docs/issue_backlog.md) 是任务规划基线，实时负责人、进度、阻塞和验收状态在 [GitHub Issues](https://github.com/LH-star/XA-202601-agent-demo/issues) 更新。

| 岗位 | 主目录 | 上游/调用方 | 下游/调用对象 | 主要输入 | 主要输出 | 当前状态 | 最小验收入口 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 同学 1：系统架构与集成 | `common/`、`pipeline/` | CLI、数据读取层、同学 3–6 的实现 | `Preprocessor`、Scene/Quality/Decision、Router/Detector、Selector | `ImageInput`、`PipelineComponents` | `PipelineResult`、标准 JSON、fallback 与耗时 | **正式基础 + AUTO 硬件装配完成**：`sensor_v1`、Scene/Decision 和两条候选 Detector 已在真实 Ascend310B4 ACL Pipeline 执行；候选晋级仍受官方 New-mAP50/KRR 约束 | `python -m pytest -q tests/test_contracts_v1.py tests/test_pipeline_v1.py tests/test_formal_pipeline.py` |
| 同学 2：多模态数据工程 | `data_pipeline/`、数据类 `tools/` | 受限原始 IR/SAR、YOLO 标签、classes | 同学 3 场景、同学 4 检测、同学 5 增量 | 原始图像、标签、`classes.txt`、canonical split 配置 | `base_split_v1`、manifest、Dataset、`dataset.yaml` | **正式基础** | `python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"` |
| 同学 3：场景认知与决策 | `scene_understanding/`、`decision/` | 在线 Pipeline | `DetectorRouter`（仅通过 `detector_id` 请求） | `ImageInput`、`SceneResult`、`QualityResult` | `SceneResult`、`QualityResult`、`StrategyResult` | **scene/decision 本地正式模型 + reference fallback**：formal Pipeline 已可调用两者；`strategy_ablation_v1` 中 `decision_v1` 未超过 `rule_decision_v1`，不在 test 上调参 | `python -m pytest -q tests/test_scene_experiment.py tests/test_scene_model.py tests/test_decision_model.py tests/test_strategy_ablation.py tests/test_interfaces.py` |
| 同学 4：目标检测 | `detection/` | `DetectorRouter`、在线 Pipeline | `IncrementalSelector`、同学 6 导出/部署 | `ImageInput`、`DetectionRequest` | `DetectionResult`、模型资源、ONNX | **IR/SAR 本地正式模型已交付并由 formal Pipeline 执行** | `python -m pytest -q tests/test_detection_experiment.py tests/test_yolo_backend.py tests/test_formal_pipeline.py` |
| 同学 5：增量学习 | `incremental/` | 在线 Pipeline；离线模型晋级流程 | 模型注册与同学 1 集成 | `ImageInput`、`DetectionResult`、基础/候选模型版本 | `IncrementalSelectionResult`、`IncrementalEvaluationResult` | **R2 Round 1 重训候选等待官方评估**：两份六类权重、KD 证据、交接哈希和 140 图饱和扫描均通过；正式 New-mAP50/KRR 到达前不晋级 | `python -m pytest -q tests/test_incremental_training.py tests/test_incremental_evaluator.py` |
| 同学 6：部署与性能 | `deployment/` | 已登记的场景、决策、检测和增量候选 ONNX/OM、测试输入 | 同学 1 集成与比赛报告 | 模型资源、输入输出规范、设备环境 | 模块 Contract、`DeploymentTimingResult`、`DeploymentBenchmarkResult` | **板端技术验收完成**：`ascend310b4_acl` 的匿名 AUTO 完整路径运行 `sensor_v1`、场景、决策和六类别 IR/SAR 候选，完整读图到写结果为 `9.76 FPS`；官方最终评分和候选晋级仍待完成 | `python -m pytest -q tests/test_deployment_backend.py tests/test_deployment_benchmark.py tests/test_deployment_formal_models.py tests/test_ascend_command_builder.py tests/test_formal_pipeline.py` |

评分责任不因接口分层而改变：同学 4 对检测 mAP50 负责，同学 5 对 New-mAP50/KRR 负责，同学 6 对真实板端 FPS 负责；同学 1 负责统一集成但不代替其他岗位训练模型。

`pipeline/` 是跨模块编排层；`tools/` 是公共命令入口。任何跨边界字段都以 [Contracts v1](docs/module_contracts.md) 为准，不得在模块内重新定义 `FrameMeta`、`ImageInput`、`SceneResult`、`QualityResult`、`StrategyResult`、`DetectionRequest`、`DetectionResult`、`IncrementalSelectionResult`、`IncrementalEvaluationResult`、`DeploymentTimingResult` 或 `PipelineResult`。

## 本轮接口兼容性与迁移

本轮硬化中，以下 Protocol 方法签名保持不变，主要结果字段也未修改：`SceneAnalyzer.analyze`、`QualityEstimator.assess`、`DecisionEngine.plan`、`Detector.detect`、`IncrementalSelector.select`。整体属于签名兼容；变化集中于严格验证、错误语义、资源登记、数据/工具发布流程，包括完整保留 `FrameMeta`、规范并聚合 warnings、拒绝坏标签和未知 scene、严格校验 registry，以及保证 CLI 与数据写入的事务性。

负责人必须修改两个调用或配置点：

1. 构造 `YoloDetector` 时，显式传入必填的 `model_version`；版本必须来自验证通过的 registry `version`，不能从 `model.pt`、`best.pt` 等文件名猜测。
2. registry 条目必须提供 `version` 和 `reproduce_command`，路径使用仓库相对、可移植的表示；正式资源还要补齐真实资源路径、SHA256 和评估资料。

registry 资源 ID `det_ir_v1` 与稳定 Router ID `det_ir` 属于不同命名空间，集成时必须显式映射：构造 `YoloDetector` 时使用 `detector_id="det_ir"`，`PipelineComponents.detectors` 的字典键也使用 `det_ir`，而权重路径和版本来自 `det_ir_v1` 对应的 registry 资源。

按职责查看迁移细节：[公共 Contract 与序列化](common/README.md)、[数据读取与标签](data_pipeline/README.md)、[Pipeline identity、warnings 与 registry](pipeline/README.md)、[检测器构造与版本](detection/README.md)、[CLI 与事务流程](tools/README.md)。

这些迁移说明不代表官方类别增量、完整 Ascend 部署 backend 或 Ascend 交付。`scene_v1`、`decision_v1`、`det_ir_v1` 与 `det_sar_v1` 已完成本地训练/验证、资源登记和 CPU ONNX Runtime 对齐；三类模型可在 `onnx` formal Pipeline 中实际执行，IR/SAR Detector 使用 host NMS 并恢复原图坐标。`strategy_ablation_v1` 已在 test 完成一次冻结比较，结果没有给出 `decision_v1` 的检测收益，因此保持 `rule_decision_v1` 为性能基准并不在 test 上调参。能力边界以各模块 README 和 [任务清单](docs/issue_backlog.md) 为准，实时执行状态以 [GitHub Issues](https://github.com/LH-star/XA-202601-agent-demo/issues) 为准。

## 代码写在哪里

每个人优先只在自己的主目录新增或修改代码；测试写入 `tests/` 中与模块对应的 `test_<module>_*.py`。涉及公共契约、根配置或公共入口时，必须在 PR 中说明原因并邀请同学 1 与直接上下游评审。

| 负责人 | 主要写入目录 | 可维护的配套位置 | 不应直接写入 |
| --- | --- | --- | --- |
| 同学 1 | `common/`、`pipeline/` | 根 README、架构/契约/协作文档、项目排期、集成测试、报告/PPT 素材清单 | 场景、检测、增量算法实现；原始数据处理 |
| 同学 2 | `data_pipeline/` | 数据类 `tools/`、数据资源/manifest 文档、数据工程测试 | `pipeline/` 编排、检测/场景/增量训练实现 |
| 同学 3 | `scene_understanding/`、`decision/` | 场景训练/推理、质量评估、场景指令、分类与融合实验文档 | `detection/` 检测器实现、数据 split、部署后端 |
| 同学 4 | `detection/` | 检测训练/推理/评估工具、检测测试、ONNX 导出说明与 mAP 记录 | 公共契约定义、数据 split、增量训练实现 |
| 同学 5 | `incremental/` | 增量训练/评估工具、New-mAP/KRR 测试、模型版本与专项报告 | 基础检测器训练、原始数据处理、部署后端 |
| 同学 6 | `deployment/` | ONNX/OM 转换、CANN/ATC/ACL、板端程序、benchmark、视频与性能报告 | 模型训练、数据标签与 split、场景/检测策略逻辑 |

`tools/` 的归属按用途确定：数据审计、划分、manifest、图像处理由同学 2 维护；`tools/run_demo.py` 是同学 1 的公共演示入口。任何人都不要为了方便在别人的目录中添加算法实现；跨目录需求先在 Issue 和 PR 中写清楚调用关系。

分工文档中涉及“IR/SAR 空间对齐、同步增强、天气/遮挡监督标签、多模态特征融合”的内容均为候选技术路线。当前数据没有明确配对或监督证据时，不得直接作为默认实现；先由同学 2 审计配对关系和标签依据，再由同学 1 组织接口评审。

## 正式模型与资源交付

模型岗位不通过 Git 提交大权重，而是提交可追踪的资源登记、配置、指标和复现方法。完整接入流程见 [正式模型接入指南](docs/model_integration_guide.md)，登记格式参照 [模型注册样例](configs/model_registry.example.yaml)。

| 字段 | 要求 |
| --- | --- |
| `model_id` | registry 内唯一的 `lower_snake_case` 资源 ID，可使用 `det_ir_v1`；它不自动等于稳定 Router `detector_id`（如 `det_ir`），集成时必须显式映射 |
| `version` | 可追踪版本，不使用含义不稳定的 `latest` 代替 |
| `owner` | 对应岗位负责人，例如 `student_4` |
| `artifact_path` | `artifacts/models/` 下的仓库相对路径，不写个人电脑绝对路径 |
| `sha256` | 权重确定后的 64 位小写摘要，用于确认成员拿到同一资源 |
| `dataset_version` | 训练和评估使用的冻结数据/split 版本，例如 `base_split_v1` |
| `config_path` | 可提交的训练、推理或导出配置路径 |
| `metrics_path` | 可提交的 JSON/CSV 指标、评估口径和数据子集说明 |
| `reproduce_command` | 可复制的训练、评估或导出命令，注明必要依赖和设备 |

在 `PipelineComponents.detectors` 中，`detectors` 字典键必须等于对象的 `detector_id`；这个稳定路由 ID 与 registry 资源 ID 之间由集成代码显式映射。

当前的 `configs/model_registry.example.yaml` 只是**草案模板**，用于说明字段结构；其中 `artifact_path`、`config_path`、`metrics_path`、样例输入路径以及整条 `reproduce_command` 都可能仍是占位内容，并不表示仓库已经包含可访问权重、配置、指标或训练产物。`sha256` 只允许在权重尚未定稿的草案阶段省略。正式集成前必须换成真实可访问路径、能够实际执行的模型专用复现命令、确定的 `version` 和 64 位 `sha256`。YOLO 接入还必须向 `YoloDetector` 传入显式 `model_version`，不得从 `model.pt`、`best.pt` 等文件名推断版本。

原始数据、权重文件、本机 `artifacts/`、`runs/`、缓存和设备日志不提交 Git。正式模型必须先通过本模块单元测试、固定 test split 评估、资源哈希核对和 Pipeline 集成测试，才能替换默认 reference。

## 岗位阅读入口

`docs/issue_backlog.md` 是项目的**任务规划基线**，保存任务编号、依赖和验收口径；[GitHub Issues](https://github.com/LH-star/XA-202601-agent-demo/issues) 是实时领取、每日进度、阻塞和关闭状态入口。成员必须先阅读自己的岗位交付卡，再领取已分配的 Issue 并创建同编号任务分支；模块 README 不单独维护任务进度。

所有成员开始开发前都要按顺序阅读：

1. 本 README：了解在线/离线链路、模块状态、代码边界和 Git 流程；
2. [模块接口契约](docs/module_contracts.md)：确认跨模块输入输出、错误和 JSON 规则；
3. [正式模型接入指南](docs/model_integration_guide.md)：确认模型代码、权重、注册和 Pipeline 装配位置；
4. [团队协作说明](docs/team_collaboration.md)：确认分支、PR、评审和发布规则；
5. [任务清单](docs/issue_backlog.md)：确认岗位交付卡、任务编号、依赖和验收标准，再到 [GitHub Issues](https://github.com/LH-star/XA-202601-agent-demo/issues) 领取和更新实时进度；
6. 自己模块的 README：确认当前文件作用、reference 边界和退役条件。

| 岗位 | 主要目录 | 必须补充阅读 |
| --- | --- | --- |
| 同学 1 总负责人 | `common/`、`pipeline/` | [pipeline/README.md](pipeline/README.md)、[模块接口契约](docs/module_contracts.md) |
| 同学 2 数据工程 | `data_pipeline/`、数据类 `tools/` | [data_pipeline/README.md](data_pipeline/README.md)、[manifest 字段说明](docs/manifest_schema.md)、[数据交接说明](docs/data_engineering_handoff.md) |
| 同学 3 Scene Agent | `scene_understanding/`、`decision/` | [场景 README](scene_understanding/README.md)、[决策 README](decision/README.md)、[场景 manifest](docs/scene_manifest.csv) |
| 同学 4 Detector Agent | `detection/` | [detection/README.md](detection/README.md)、各数据版本的 `dataset.yaml` |
| 同学 5 增量学习 | `incremental/` | [incremental/README.md](incremental/README.md)、[增量 manifest](docs/incremental_split_manifest.csv) |
| 同学 6 昇腾部署 | `deployment/` | [deployment/README.md](deployment/README.md)、[模型接入指南](docs/model_integration_guide.md) |

`scene_manifest.csv` 和 `incremental_split_manifest.csv` 使用相对于各自 manifest 的路径。成员仍须先运行 bootstrap 生成本机 `artifacts/yolo_dataset`；仅拉取 CSV 而没有受限图片时无法读取样本。

## 第一次操作步骤

新成员第一次开始任务时按下面顺序执行；后文提供完整 PowerShell 命令：

1. 接受仓库协作者邀请，克隆仓库并切换到最新 `develop`；
2. 按“岗位阅读入口”读完公共规则和自己的模块 README；
3. 创建 `.venv`，安装 `requirements.txt` 中的公共依赖；
4. 运行 `python -m pytest -q`，确认公共基线正常；
5. 持有原始数据的成员运行 `tools.bootstrap_local_data`，确认 `base_split_v1` 初始化成功；
6. 在 Issue 或组内领取一个任务，确认负责人、依赖、交付物和验收标准；
7. 从最新 `develop` 创建一个短期任务分支，只修改自己的模块、关联测试和必要文档；
8. 本地测试通过后只暂存本任务文件，push 功能分支并创建目标为 `develop` 的 PR；
9. 根据审核意见继续推送同一分支，检查通过并获批后再合并；`master` 只接受阶段发布 PR。

## 成员从本地开发到 GitHub 合并的完整流程（Windows PowerShell）

这一节是每位成员第一次提交代码时的操作手册。按顺序执行即可；**分支对应一项任务，不对应一个人**。所有普通任务从 `develop` 创建短期分支，经 PR 合回 `develop`，不得直接推送 `master` 或 `develop`。

### 1. 第一次加入项目：GitHub 权限、Git 身份与克隆

1. 在 GitHub 接受本仓库的协作者邀请；没有写入权限时先联系同学 1，**不要**新建个人 fork 后自行修改流程。
2. 确认本机安装 Git：`git --version`。首次使用本机 Git 时配置自己的署名和邮箱；邮箱应与 GitHub 账号一致。
3. 使用 HTTPS 克隆时，首次 `git push` 可能要求在浏览器登录 GitHub 或输入 Personal Access Token。Token 只在本机凭据管理器中保存，绝不写入代码、README、Issue 或聊天记录。

```powershell
# 首次使用 Git 时只需配置一次；把示例值替换为自己的信息。
git config --global user.name "你的 GitHub 用户名或姓名"
git config --global user.email "你的 GitHub 注册邮箱"

# 克隆公共仓库并进入项目。
git clone https://github.com/LH-star/XA-202601-agent-demo.git
cd XA-202601-agent-demo

# 首次克隆后切换到 develop；现代 Git 会自动跟踪 origin/develop。
git fetch origin
git switch develop
git pull --ff-only origin develop

# 必须看到 develop；空输出表示没有未提交修改。
git branch --show-current
git status --short
git remote -v
```

如果较旧版本的 Git 提示本地没有 `develop`，再用下面的兼容命令建立跟踪分支：

```powershell
git switch -c develop --track origin/develop
```

### 2. 先确认职责、接口和当前基线

开始编码前按上面的“岗位阅读入口”完成公共文档和本模块 README 阅读，并在 Issue 或组内确认自己领取的任务、依赖和验收标准。没有明确任务时不要先创建分支或跨目录试写实现。

建立本机 Python 环境、安装基础与测试依赖，并确认公共基线正常：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 开始任务前先验证 develop；失败时先报告完整错误，不要直接在故障基线上开发。
python -m pytest -q
git status --short
```

`requirements.txt` 当前只覆盖公共代码、数据工具和测试所需的基础依赖，不包含所有模型训练与硬件工具。比如 Ultralytics YOLO、PyTorch、CANN/ATC/ACL 应由对应模块负责人先在模块 README 或专项依赖文件中记录安装方式和经过验证的版本，再按实际环境安装；不要为了一个岗位的工具链强制所有成员安装整套依赖。

`.venv/`、原始数据、处理后大数据集、模型权重、`runs/`、缓存、日志和本机生成物均不得提交。模型只提交版本说明、配置、共享位置、SHA256、数据版本和指标。

### 3. 每次领取任务：从最新 `develop` 创建任务分支

```powershell
# 先回到公共基线，并保证工作区干净。
git switch develop
git status --short
git pull --ff-only origin develop

# 一个分支只对应一个 Issue；请把名称替换成实际任务。
git switch -c feat/<module>-<task>

# 确认没有在 develop 上开发。
git branch --show-current
```

分支示例：

```text
feat/data-pipeline-audit
feat/scene-agent-baseline
feat/detector-ir-training
feat/incremental-replay
feat/deployment-onnx-check
feat/pipeline-v1
fix/pipeline-contract-mismatch
docs/competition-report
```

如果 `git status --short` 在切换前有输出，先处理自己的未提交改动；不要带着别人的改动执行 `git pull`、创建新分支或提交。

下面是一个可直接复制的完整示例，以“完善根 README 和协作测试”这项文档任务为例。普通成员应按同样方式把分支名和 `git add` 后的文件列表换成自己负责的模块文件：

```powershell
git switch develop
git pull --ff-only origin develop
git switch -c docs/root-readme-github-flow

# 完成编辑后验证并精准暂存。
python -m pytest -q tests/test_collaboration_docs.py
git diff --check
git add README.md tests/test_collaboration_docs.py .github/pull_request_template.md docs/xa-202601-two-layer-architecture-v2.png docs/xa-202601-two-layer-architecture-v2.svg
git diff --cached
git commit -m "docs: clarify onboarding and GitHub workflow"
git push -u origin HEAD
```

本 README 其他命令中的 `<模块文件>`、`<任务分支名>`、`<module>`、`<task>` 和 `<模块关键词>` 都是必须替换的占位符，不能把尖括号原样输入 PowerShell。

### 4. 开发时遵守模块边界

- 同学 1 维护 `common/`、`pipeline/`、集成测试和公共文档；不代替其他岗位实现其算法。
- 同学 2 维护 `data_pipeline/` 与数据类 `tools/`；不得修改原始数据。
- 同学 3、4、5、6 分别在自己的模块目录实现算法、测试和必要 README。
- 新业务实现必须使用 [Contracts v1 过渡期规则](docs/module_contracts.md#contracts-v1-过渡期导入规则)，不得复制公共 dataclass 或私自新增另一套 JSON。
- 跨目录、公共契约、`classes` 或数据 split 的改动，先在 Issue 说明，再邀请同学 1 和直接上下游评审。

目前真正可运行的内容、基线与未完成项见各模块 README。`tools/run_demo.py` 与 `tools/run_pipeline_v1.py` 使用 Contracts v1 参考组件；`tools/run_formal_pipeline.py` 使用已验证的本地正式 Scene/Decision/Detector 制品，但不代表增量或 Ascend 指标。

### 5. 提交前：测试并只暂存自己的文件

```powershell
# 先运行与任务相关的测试；把关键词替换为自己的模块。
python -m pytest -q tests -k "<模块关键词>"

# 再运行全量测试，并检查格式与变更范围。
python -m pytest -q
git diff --check
git status --short
git diff

# 只暂存本任务的代码、测试和必要文档。禁止使用 git add .。
git add <模块文件> <测试文件> <必要文档>

# 只检查暂存区；确认没有数据、权重或他人文件后才提交。
git diff --cached --check
git diff --cached
git commit -m "feat(<module>): <简短说明>"
```

提交信息使用 `feat`、`fix`、`test`、`docs` 或 `refactor`。没有测试时，必须在 PR 中如实说明原因和补测计划，不能写“已通过”。如果误暂存了文件，提交前执行 `git restore --staged <文件路径>`，再重新精准 `git add`。

### 6. 推送到 GitHub 并创建 Pull Request

```powershell
# 推送当前任务分支；HEAD 会自动使用你当前实际的分支名。
git push -u origin HEAD
```

推送成功后，在 GitHub 仓库网页完成以下操作：

1. 点击 **Compare & pull request**，或进入 **Pull requests -> New pull request**；
2. 选择 `base: develop`；
3. 选择 `compare: 你的 feat/*、fix/* 或 docs/* 分支`；
4. 确认比较页只包含本次任务文件；
5. 按仓库 PR 模板填写目标、负责模块、输入输出、使用的 Protocol、运行命令、测试结果和 Contracts 影响；
6. 邀请同学 1 与直接上下游成员评审，然后创建 PR。

普通成员的 PR 目标永远是 `develop`，不是 `master`。只有同学 1 或其指定集成人员可以在发布时创建 `develop -> master` PR。

若 `git push` 报权限错误，依次检查：GitHub 是否已接受协作者邀请、登录的 GitHub 账号是否有仓库写权限、`git remote -v` 是否指向本仓库。不要把密码或 Token 发到群里。

### 7. PR 评审、补充修改与同步公共分支

评审意见修改后，仍在**原任务分支**继续提交和推送；GitHub 会自动更新同一个 PR：

```powershell
git add <本次修改文件>
git commit -m "fix(<module>): address review"
git push
```

当 GitHub 提示任务分支落后 `develop` 或发生冲突时，使用 merge 同步，不使用 rebase：

```powershell
git fetch origin
git merge origin/develop

# 解决冲突后重新验证，再推送更新后的任务分支。
python -m pytest -q
git diff --check
git add <已解决文件>
git commit -m "merge: sync develop"
git push
```

接口冲突不得靠覆盖文件解决，应回到 [模块接口契约](docs/module_contracts.md) 对齐字段、调用方向和责任人。

### 8. PR 合并后：更新本地并清理任务分支

PR 被同学 1 合入 `develop` 后，所有人执行：

```powershell
git switch develop
git pull --ff-only origin develop

# <任务分支名> 替换为刚才合入的实际名称。
git branch -d <任务分支名>

# 只有 GitHub 没有自动删除远端分支时才执行。
git push origin --delete <任务分支名>
```

新人第一次交付的最低闭环是：知道自己的模块边界，在任务分支完成改动，通过本地验证，只提交负责文件，创建 `-> develop` 的 PR，按评审意见修改，并在合并后同步本地 `develop`。

## 文档导航

本 README 的“成员从本地开发到 GitHub 合并”用于第一次照抄操作；[团队协作说明](docs/team_collaboration.md) 记录分支保护、冲突、发布和例外处理的详细规则。两处规则冲突时，以团队协作说明为准。

| 文档 | 用途 |
| --- | --- |
| [docs/team_collaboration.md](docs/team_collaboration.md) | 分支保护、PR 审核、冲突处理、上传限制与 `develop -> master` 发布规则 |
| [.github/pull_request_template.md](.github/pull_request_template.md) | GitHub 创建 PR 时自动加载的填写模板 |
| [docs/module_contracts.md](docs/module_contracts.md) | Contracts v1 类型、Protocol、JSON/序列化和迁移边界 |
| [docs/model_integration_guide.md](docs/model_integration_guide.md) | 正式模型代码位置、权重目录、输入输出类型、资源登记与 `PipelineComponents` 装配方法 |
| [docs/xa-202601-two-layer-architecture-v2.png](docs/xa-202601-two-layer-architecture-v2.png) | 业务流程图与模块交互图；包含当前完成度、接口和硬件流转链路 |
| [docs/issue_backlog.md](docs/issue_backlog.md) | 任务规划基线；包含同学 3–6 岗位交付卡、第 1–4 周任务、依赖和验收标准，实时状态在 GitHub Issues |
| [data_pipeline/README.md](data_pipeline/README.md) | 数据工程命令、manifest、Dataset 与专项验收 |
| [docs/data_engineering_handoff.md](docs/data_engineering_handoff.md) | 数据资产向场景、检测、增量和集成岗位的交接说明 |
| [docs/manifest_schema.md](docs/manifest_schema.md) | 各数据清单字段说明 |
| [docs/call_examples.md](docs/call_examples.md) | 检测、场景、增量和全流程的最小调用示例 |
| `docs/superpowers/` | 历史规划与实施记录，仅供追溯，不作为日常开发规范 |

## 开发约束

- 任务从最新 `develop` 创建短生命周期分支，普通 PR 的目标分支必须是 `develop`。
- 不直接推送 `master` 或 `develop`，也不提交 `.venv/`、原始数据、模型权重、`runs/`、缓存和本地生成物。
- 仅修改自己的模块、关联测试和必要文档；公共契约改动需要同学 1 与直接上下游评审。
- 模型成果以 `model_id`、版本、共享位置、SHA256、配置、指标和负责人记录，而不是把大权重提交 Git。
