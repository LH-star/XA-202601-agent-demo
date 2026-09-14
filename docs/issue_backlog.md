# XA-202601 第 1–4 周可领取任务清单

本文档把六人分工拆成可独立领取、可验收、可通过 PR 合入 `develop` 的任务。它是项目的**任务规划基线**，保存任务编号、依赖、边界和验收口径；[GitHub Issues](https://github.com/LH-star/XA-202601-agent-demo/issues) 保存实时状态、负责人、每日进度、阻塞和验收结果。每个任务对应一个短生命周期分支和一个 PR。字段、Protocol 和迁移规则只以 [模块契约](module_contracts.md) 为准，模型资源与装配方式只以 [正式模型接入指南](model_integration_guide.md) 为准；本清单引用接口，不另建一套 Contract。

## 当前单人开发模式

### 2026-09-13 旧类保持阻断与修复顺序

此节优先于下方历史“工程保底收尾”与周任务状态。可运行包已具备，但六类候选旧类保持不合格，不能仅等待官方测试集或直接宣称得分保底。

**已核实的事实：**

- 固定 106 张 R1 留出图的 AUTO 板端结果复核：基础旧类 mAP50=0.722106，增量旧类 mAP50=0、KRR=0；CPU ONNX 同样不输出旧类。此为事后诊断，不用于增量候选排序、早停或阈值调整。
- GPU 的 R2 validation 原始回传中，IR/SAR 的 C0/C1/C2 旧类代理 AP 全为 0。R2 中确有旧类 2、3 标注，并非只因没有旧类验证目标。高新类 AP 不能抵消此阻断。
- 回传 PT 与 ONNX 在同一 R2 reference 上复验，旧类最高分分别仅约 IR 0.000086、SAR 0.000917，导出前后相近；旧类输出衰减已经存在于 PT，不能归因于 OM 转换。该单样本探针只定位链路，不代表完整精度评测。
- 复核时 `incremental/data_config.py` 会删除旧类标注，`train_incremental.py` 正式预检仅允许新类标注；“不能用旧数据样本”不等于“删除指定 R2 数据中的旧类标注”。本轮已修复这一代码缺口。
- 复核时 `incremental/ultralytics_kd.py` 仅启用特征蒸馏。真实 IR/SAR 基座的只读梯度探针确认：扩头时旧分类参数完全继承，初始旧输出差异小于 1e-10；教师冻结，学生旧分类头可训练；特征 KD 对分类头偏置梯度为 0，而仅新类标签的检测损失对旧类偏置梯度为正，会产生向下更新压力。探针没有 optimizer step，也不是精度评测。本轮已在 R2 输入上增加教师旧类分类输出监督。

**逐项实施：**

1. 已完成诊断及最低筛选门禁：新类/旧类 R2 validation AP 必须均大于零；任一模态无合格候选则终止选择，不覆盖旧报告。完整拒绝原因保留在成功选择的拒绝列表中。证据见 [诊断摘要](metrics/incremental_retention_diagnosis_v1.json)。
2. 已完成训练监督修复：只用指定 R2 train/val，保留其中合法旧类和新类标注；官方预检会对照 manifest 来源类别拒绝旧的“仅新类”缓存，并禁止覆盖已有准备目录，不引入 R1 图片或标签。
3. 已完成旧类输出蒸馏代码：冻结同源基础教师，只在 R2 输入上生成教师输出；YOLO 旧类独立 sigmoid 输出使用前景锚点 Bernoulli KL，保留原特征蒸馏。单元测试覆盖旧分类头梯度、教师冻结和无前景批次；真实两图 CPU 链路完成一次训练、保存、重载和六类 ONNX 导出烟雾验证。该验证只证明接线，不代表精度。
4. R2 小规模验证证明旧类不再塌缩且新类有效后，才重新开放有限候选训练。候选排序只使用固定 R2 val；保留逐类 AP 和教师基准，最低正 AP 门禁不代替正式 KRR 验收。
5. 通过上述门槛后再更新 ONNX/OM，复核新旧类结果和同配置全流程 FPS。当前板端七模型、阈值、预处理和历史证据均不变；官方结果仍需隐藏测试与官方脚本。

本轮已完成第 1-3 项代码与本地验证；第 4-5 项尚未完成。不得把训练代码修复解释为已有新的合格权重，也不得用 CPU 烟雾结果代替 R2 validation、KRR 或官方成绩。

**2026-09-14 双检测器救援实施状态：**已新增 `ClassPartitionDetector` 和 v4 acceptance profile。增量板端路径显式同时加载基础四类检测器与六类候选检测器，只接收基础模型的 0-3 类和候选模型的 4-5 类，再执行确定性的分区 NMS；旧版 `run_fallback.sh`、v3 profile 和已回收证据不改写。当前只完成代码级测试，尚未宣称官方得分；下一步必须在 310B 运行三组官方测试集输出并由 `evaluate_tzb.py` 计算 mAP50、New-mAP50、KRR。

### 2026-09-13 工程保底收尾状态

- 已完成：PR #89 的七份 OM 身份核对；四类基础模型 106 张固定 R1 test 的 ONNX/OM 批量比对；板端三组预测目录演练；官方评分脚本 dataclass 动态导入兼容修复。
- 转换证据：原始严格张量 0/106 通过，受限语义规则 101/106 通过，完整失败记录保留。整体 mAP50 0.780672 -> 0.781542；SAR 23 张子集 0.510011 -> 0.494426，不能以整体均值掩盖这一风险。没有据此训练、选择增量候选或调整阈值。
- 工程演练：基础模型/增量模型在 106 张基础图上的完整流程为 10.294/10.258 FPS；两张 R2 图只确认第三组输入输出，不报告正式 New-mAP 或 KRR。
- 下一门槛：封存带风险说明的可运行工程包；官方测试集到达后以同一配置输出三组预测，调用官方脚本评分。旧的周任务状态保留为历史，不代表仍需等待板卡或重新训练。

详见 [部署入口](../deployment/README.md#工程保底包与三组运行入口) 和 [批量证据](metrics/base_batch_closeout_v1.json)。

当前项目由一名开发者按关键路径独立推进。历史六人岗位编号保留，用于追溯模块边界、比赛责任和既有 GitHub Issue；它们不再表示需要等待其他成员交付。实时状态仍可在 GitHub Issues 记录，但本清单以以下顺序作为唯一开发优先级：

| 顺序 | 交付阶段 | 依赖与完成门槛 |
| --- | --- | --- |
| 1 | 环境与数据门禁 | `base_split_v1`、IR/SAR sensor view、训练依赖和全量测试稳定 |
| 2 | IR/SAR 正式检测基座 | `det_ir_v1`、`det_sar_v1` 的固定 test mAP50、SHA256、PT/ONNX 交付 |
| 3 | scene_v1 正式接入 | 像素场景模型复验、adapter、ONNX 和模型注册完成 |
| 4 | `decision_v1` | 当前已完成已知模态路由基线；后续只用 train/val 检测收益扩展监督，规则策略保留为 fallback |
| 5 | 正式 Pipeline | 本地正式装配、IR/SAR 实图、显式 unknown fallback 与 `strategy_ablation_v1` 已完成；学习策略未提升，后续只补 train/val 策略 v2、正式增量与部署 backend |
| 6 | 官方类别增量 | Round 1 训练数据与重训候选已到位，等待官方增量测试集；不得使用 base 图像或标签训练 |
| 7 | ONNX/OM/ACL 与 310B | 先完成 ONNX Runtime CPU 对齐；板卡与 CANN 可用后补真实 OM、ACL、FPS |
| 8 | 冻结交付 | 复现实验、发布验收、报告和演示视频完成后才进入提交窗口 |

reference、proxy、CPU 和硬件实测结果必须分开登记。未到位的官方增量数据、GPU 或 310B 环境只能标记为 `blocked`，不得以演示或模拟结果替代比赛指标。

## GitHub Issue 执行规则

1. 总负责人从本清单选择依赖已满足的任务发布到 GitHub；依赖阻塞任务保留在路线图，不提前分配。
2. 成员只处理分配给自己的一个当前 Issue，在正文中回复预计完成日期并从最新 `develop` 创建同编号分支。
3. 一个 Issue 对应一个短生命周期分支和一个 PR；PR 正文使用 `Closes #<Issue 编号>`。
4. Issue 正文必须包含当前公共基线、输入资源、允许与禁止修改范围、接口、每日执行节奏、交付物、验收命令、阻塞模板和 Definition of Done。
5. GitHub Issues 保存实时状态；本文件仅在任务范围、依赖、验收口径或四周排期发生变化时修改，不逐日复制评论。
6. 未完成全部验收项不得关闭 Issue；依赖未满足时添加 `blocked` 标签并说明需要谁提供什么。

### 任务编号说明

任务编号格式为 `W<项目里程碑周次>-S<同学编号>-<序号>`。其中 **W 表示项目里程碑周次**，用于表达任务的前后依赖，**不是成员开始工作的日期**；S 才表示负责同学。六名成员都从第 1 周开始，只是当前完成度不同，因此当前发布队列会同时出现 W1、W2 和 W3。

例如：

| 当前任务 | 为什么不是 W1 |
| --- | --- |
| 同学 2：`W2-S2-02`、`W3-S2-01` | canonical sensor views 已完成；增强候选研究已收口，raw 保持默认，不再作为后续阻塞 |
| 同学 4：`W2-S4-01/02` | `W1-S4-01` YOLO 最小训练与推理链路已完成，当前进入第二阶段 IR/SAR 独立基线 |
| 同学 3、5、6 的 W1 任务 | 对应第一阶段接口或交付规范仍需正式验收，因此继续使用 W1 编号 |

任务编号发布后保持稳定，不因为实际开始日期、延期或提前完成而重编号。进度日期写在 GitHub Issue 评论中。

### 当前公共基线

```text
base branch: develop
contract version: 1.0
data version: base_split_v1
train/val/test: 540/104/106
classes: soldier / small_aircraft / warship / tank
```

所有成员开始任务前必须拉取最新 `develop`、初始化本地固定数据并运行全量测试。数据哈希或文件集合不一致时立即停止，不得自行修改 canonical split、标签或 manifest 来绕过校验。

### 比赛方案硬约束

- 2026 年 9 月 15 日前提交作品，最终交付必须包含总体方案、源代码、可执行程序、程序说明、实验结果、增强数据与生成说明、310B 演示视频；
- 在线闭环至少包含场景认知、任务决策、目标检测三个不同功能模型，规则组件只能作为 reference 或 fallback；
- 所有正式模型最终都要在昇腾 310B 上运行，CPU/ONNX Runtime 只用于开发验证；
- 增量任务是多轮类别增量，每轮只使用官方增量数据集训练，并在旧类别与新增类别组成的测试集上报告 New-mAP50 和 KRR；
- 增量阶段不得读取 base 图像或标签；是否允许基础模型之外的旧类原型、特征或 Fisher 信息，等待组委会进一步确认；
- 比赛计分口径为 mAP50；基础检测、New-mAP 和 KRR 中的 old-mAP 均按同一 mAP50 口径计算，mAP50-95 只作为辅助诊断指标；
- 最终文件名会屏蔽标识，正式场景模型不得读取文件名或 metadata 中的 scene 真值；sensor_type 的外部来源仍需确认；
- IR 与 SAR 是独立模态数据，本次比赛不强制多模态融合；继续采用独立专家与决策级协同，不引入双图配对、像素级同步融合或同步增强。

### 9 月 15 日倒排

| 截止窗口 | 必须完成 | 失守影响 |
| --- | --- | --- |
| 7 月 31 日–8 月 7 日 | #16 sensor views；#21 场景模型 smoke；#17/#18 配置与训练入口；#23 ORT 工具骨架 | 检测和部署关键路径继续阻塞 |
| 8 月 8 日–8 月 16 日 | 场景、IR/SAR 检测正式权重与 ONNX；决策策略动作空间和离线收益生成 | 无法形成三个不同功能模型 |
| R2 Round 1 预检后 7 天内 | 分别完成 IR/SAR 无旧基础样本类别增量 baseline、时间和收敛记录 | 无法形成首轮候选模型 |
| 后续官方测试集到达后 14 天内 | 完成 New-mAP50/KRR、KD/LwF 消融和晋级记录 | 增量 20 分与效率 10 分风险高 |
| 最迟 8 月 25 日 | 获得可用 310B/CANN/ATC/ACL 环境并开始全模型上板 | 最终参赛合规性进入高风险 |
| 8 月 26 日–9 月 3 日 | Scene/Decision/Detector/增量候选模型 OM、ACL 与精度对齐 | 无法完成全模型 310B 验收 |
| 9 月 4 日–9 月 9 日 | 正式 Pipeline、完整单帧计时、FPS、fallback、演示回归 | 无法留出材料修订时间 |
| 9 月 10 日–9 月 12 日 | 总体报告、用户手册、数据说明、视频和安全交付包 | 作品完整性风险 |
| 9 月 13 日–9 月 15 日 | 只做最终复核与提交，不新增模型路线 | 无提交缓冲 |

## 当前发布队列

当前共发布 1 个总览 Issue 和 11 个岗位 Issue。GitHub Issues 与 PR 保存实时状态，本表只记录稳定任务范围、依赖和排期决定，不记录 PR 复审进度。发布不等于依赖已经满足；暂缓不等于完成，依赖未满足的任务不得绕过上游自行改数据或接口。

| GitHub | 任务 | 负责人 | 当前目标 | 执行规则 | 推荐分支 |
| --- | --- | --- | --- | --- | --- |
| [#19](https://github.com/LH-star/XA-202601-agent-demo/issues/19) | 总览 | 同学 1 | 领取、汇报与验收入口 | 开放，持续维护 | `develop` 上只做审核，不在总览分支写模型 |
| [#13](https://github.com/LH-star/XA-202601-agent-demo/issues/13) | `W1-S3-01` | 同学 3 | 场景与质量接口 baseline | 已完成；reference 不代表正式模型 | `feat/scene-quality-baseline` |
| [#14](https://github.com/LH-star/XA-202601-agent-demo/issues/14) | `W1-S5-01` | 同学 5 | 冻结 base/incremental 数据协议 | 已完成；正式算法见 #22 | `feat/incremental-data-protocol` |
| [#15](https://github.com/LH-star/XA-202601-agent-demo/issues/15) | `W1-S6-01` | 同学 6 | ONNX 模型交付规范 | 已完成；可执行工具见 #23 | `feat/deployment-onnx-spec` |
| [#34](https://github.com/LH-star/XA-202601-agent-demo/issues/34) | `W2-S1-02` | 同学 1 | 对齐比赛评分契约与三模型验收 | 契约门禁已完成；正式权重装配也已完成 | `codex/competition-contract-alignment` |
| [#16](https://github.com/LH-star/XA-202601-agent-demo/issues/16) | `W2-S2-02` | 同学 2 | canonical IR/SAR YOLO sensor views | 已完成 | `feat/data-sensor-views` |
| [#17](https://github.com/LH-star/XA-202601-agent-demo/issues/17) | `W2-S4-01` | 同学 4 | 训练 `det_ir` baseline | 已完成；正式指标与 ONNX 证据已进入 develop | `feat/detection-ir-baseline` |
| [#18](https://github.com/LH-star/XA-202601-agent-demo/issues/18) | `W2-S4-02` | 同学 4 | 训练 `det_sar` baseline | 已完成；正式指标与 ONNX 证据已进入 develop | `feat/detection-sar-baseline` |
| [#21](https://github.com/LH-star/XA-202601-agent-demo/issues/21) | `W2-S3-01` | 同学 3 | 四场景像素分类模型 | 已完成；固定 test、PT/ONNX、CPU 对齐和 formal Pipeline 注入均有证据 | `feat/scene-classifier-v1` |
| [#22](https://github.com/LH-star/XA-202601-agent-demo/issues/22) | `W2-S5-01` | 同学 5 | 无旧基础样本类别增量 baseline | 通用算法与 GPU 重训完成；候选通过 140 图饱和门禁，等待官方增量测试集评估 | `feat/incremental-no-old-data-v1` |
| [#23](https://github.com/LH-star/XA-202601-agent-demo/issues/23) | `W2-S6-01` | 同学 6 | ONNX 检查与 CPU 推理验证 | 已完成；四模型 ORT/检查/报告入口已交付 | `feat/deployment-onnx-check` |
| [#33](https://github.com/LH-star/XA-202601-agent-demo/issues/33) | `W3-S2-01` | 同学 2 | 分模态增强候选与排除清单 | 已关闭；现有证据支持 raw 默认，候选模式保留但不继续扩展 | `feat/data-independent-augmentation` |

同学 1 当前负责 Issue 分配、Contract 答疑、PR 审核和公共基线维护；`W3-S1-01` 等场景、决策、检测三个不同功能的正式模型入口具备后再发布。

### 后续 Issue 发布门禁

后续任务不按日期一次性全部发布，而是在上游产物达到可开发状态时发布：

| 最晚检查点 | 可发布任务 | 发布条件与可先行工作 |
| --- | --- | --- |
| 8 月 7 日 | `W3-S3-01` 决策策略模型 | 即使 #17/#18 尚未产出最终指标，也应先发布接口、动作空间、配置、adapter、训练入口和测试；真实收益标签只等待检测 train/val 结果，不等待 test |
| #23 合并后 | `W3-S6-01` ORT backend | 通用检查器和 toy ONNX 测试通过；正式模型到达后逐一补对照 |
| R2 Round 1 预检通过后 | `W3-S5-01` 无旧数据优化 | 类别 4/5、标签格式、IR/SAR 路由和数据许可已冻结；不得用旧基础样本填充等待期 |
| Scene/Decision/Detector adapter 均可注入后 | `W3-S1-01` 正式装配 | 至少三个不同功能模型已有真实权重、配置和 registry 草案 |
| 310B 环境可用后 | `W4-S6-02` 全模型实机部署 | CANN/ATC/ACL 版本、设备权限、测试输入和模型 ONNX 已准备 |

`W3-S3-01` 是当前最容易被依赖链拖延的关键任务：同学 3 完成 #21 后立即切入，不需要等待同学 4 完成全部 test 报告；但不得用 test 结果生成决策监督或调动作。

## 已发布 Issue 逐项交付清单

本节是当前已发布 Issue 的离线完整索引，固定记录任务边界、依赖、代码落点、交付物和验收口径。GitHub Issue 正文可以补充操作细节，Issue 评论和 PR 保存实时负责人、进度、阻塞与审核结论；两者冲突时按以下顺序处理：

1. Python 签名与字段：`common/interfaces.py`、`common/contracts_v1.py`、`schemas/`；
2. 数据版本与划分：`configs/data_split_v1.yaml`、`docs/base_split_manifest.csv`；
3. 稳定任务范围与依赖：本文件；
4. 当前执行状态和补充说明：对应 GitHub Issue 与 PR。

所有任务共同遵守：

- 不修改原始数据、canonical split、未经评审的公共 Contract 或其他成员模块；
- 不新增天气、雾、雨、遮挡或干扰监督标签；
- 模型和数据任务先完成 smoke，再完成固定 test 评估；
- 截图、工作日志、官方示例图或官方原始预训练权重只能作为辅助证据，不能单独验收；
- 正式资源登记到 `configs/model_registry.yaml`；`configs/model_registry.example.yaml` 只是字段模板；
- 大权重、原始数据、`artifacts/`、`runs/`、缓存和个人绝对路径不提交 Git；
- 每个 Issue 对应一个 PR，目标为 `develop`，正文填写 `Closes #<Issue 编号>`。

### [#19 总览：当前任务领取、汇报与验收入口](https://github.com/LH-star/XA-202601-agent-demo/issues/19)

- **负责人：**同学 1，总负责人。
- **作用：**所有成员开始任务前先阅读；保存统一同步、分支、证据、阻塞和 PR 审核流程。
- **输入：**本 backlog、模块契约、最新 `develop` 和已发布任务。
- **输出：**任务领取顺序、统一 8 步执行法、每日汇报模板和 PR 合并检查点。
- **完成口径：**各任务 Issue 与本清单一致；实时状态只更新到 GitHub，不把每日评论复制回本文件。

### [#34 W2-S1-02：对齐比赛评分契约与三模型验收](https://github.com/LH-star/XA-202601-agent-demo/issues/34)

- **负责人：**同学 1；难度中；预计 2–3 个工作日。
- **依据：**比赛方案第 4、6–8 页及组委会关于类别增量、隐藏测试文件名、独立 IR/SAR 模态、mAP50 和 310B 的补充答复。
- **必须修复：**`IncrementalEvaluationResult.krr` 不再错误限制为最大 1；KRR 允许大于 1，`old_map_before=0` 必须返回明确不可评估错误，不输出 NaN/Infinity。
- **本轮实现：**KRR 大于 1 已由 `calculate_krr`、Contract、Schema 和序列化统一支持；新增独立 `SceneDescriptionResult` / `build_scene_description`；新增 `validate_functional_model_assembly`，用 test double 验证 Scene、Decision、Detector 三个功能角色。IR/SAR 两个 Detector 仍只算目标检测一种功能。
- **必须冻结：**正式 Pipeline 验收至少包含场景认知、轻量任务决策、目标检测三个不同功能模型；规则策略只作为 fallback，不能代替正式决策模型验收。
- **场景输出：**给出结构化场景与质量结果生成场景描述的契约方案；没有真实标签的天气项输出 unknown，不虚构监督精度。
- **已冻结边界：**IR 与 SAR 作为独立模态数据输入，比赛不强制融合；v1 保持单个 `ImageInput`，不新增双图配对或同步融合 Contract。基础检测、New-mAP 和 KRR 中的 old-mAP 统一采用 mAP50。
- **外部待确认：**增量阶段能否使用旧类原型/特征/Fisher 信息、sensor_type 的可靠外部来源、最终端到端 FPS 的计时起止点。
- **#34 本轮关闭条件：**完成 KRR Contract、Schema、序列化与错误路径修复，并用测试替身验证三功能模型门禁；本轮不等待真实模型权重。
- **后续真实验收：**真实权重执行由 `W3-S1-01` 验收，届时装配场景认知、轻量任务决策和目标检测三个正式模型，并记录版本、路由和 fallback 证据。
- **验收：**契约、Schema、序列化和文档测试覆盖 KRR 大于 1、零分母、三模型装配门禁和场景描述字段；再运行全量 pytest。
- **拒绝条件：**直接修改 v1 字段而不同步 Schema/测试；为了追求融合而假设配对；把未确认问题写成既定规则。

### [#13 W1-S3-01：场景与质量接口 baseline](https://github.com/LH-star/XA-202601-agent-demo/issues/13)

- **负责人：**同学 3；难度中；预计 2–3 个工作日。
- **依赖：**`base_split_v1`、`docs/scene_manifest.csv`、Contracts v1。
- **已有基础：**`scene_understanding/baseline.py`、`decision/quality_baseline.py`、`pipeline/factory.py`。
- **允许范围：**场景 reference、质量 reference、对应测试和模块 README；不得修改公共 Contract 或 Pipeline 主控制器。
- **必须交付：**正常、unknown、坏图和非有限值行为；直接单元测试；真实 IR/SAR 各至少一张 smoke；`PipelineComponents` 注入示例；明确 reference 不代表模型精度。
- **接口：**`SceneAnalyzer.analyze(ImageInput, trace_id) -> SceneResult`；`QualityEstimator.assess(ImageInput, trace_id) -> QualityResult`。
- **验收：**`python -m pytest -q tests/test_scene_baseline.py tests/test_quality_baseline.py tests/test_interfaces.py tests/test_pipeline_v1.py`，再运行全量 pytest。
- **拒绝条件：**只改 README/截图；从文件名读出四场景后声称完成正式识别；无依据场景特判；绕过统一接口。

### [#14 W1-S5-01：冻结增量学习数据协议](https://github.com/LH-star/XA-202601-agent-demo/issues/14)

- **负责人：**同学 5；难度中；预计 2–3 个工作日。
- **依赖：**`docs/incremental_split_manifest.csv`、Contracts v1。
- **已有基础：**`tools/build_incremental_manifest.py`、`data_pipeline/dataset.py`、`incremental/buffer.py`。
- **代码落点：**新增 `incremental/manifest.py` 和 `tests/test_incremental_manifest.py`，必要时更新 `incremental/__init__.py`、selector 测试和 README。
- **必须交付：**七字段 loader；相对路径解析；`base_train/base_val/base_test` 与显式登记 incremental stage 校验；`class_ids` 正常和错误路径；结构化 `IncrementalSelectionResult` smoke。
- **边界：**在线 Selector 只选择候选，离线才训练和评估；不得创建新类别或在逐帧 Pipeline 中训练。
- **验收：**`python -m pytest -q tests/test_incremental_manifest.py tests/test_interfaces.py tests/test_data_engineering_manifests.py`，再运行全量 pytest。
- **拒绝条件：**只有工作日志；绝对路径；非法 stage/class_ids 被静默接受；修改 canonical split。

### [#15 W1-S6-01：完成 ONNX 模型交付规范](https://github.com/LH-star/XA-202601-agent-demo/issues/15)

- **负责人：**同学 6；难度中；预计 1–2 个工作日。
- **已有基础：**`deployment/export_onnx_spec.md`、`deployment/README.md`、模型登记示例和正式接入指南。
- **必须交付：**完善原有 canonical 规范；model/version、SHA256、opset、输入输出 schema、动态轴、预处理、后处理、类别来源、PT 参考输入输出和容差说明。
- **标识规则：**runtime 路由 ID 为 `det_ir/det_sar`；模型资源 ID 可为 `det_ir_v1/det_sar_v1`，两者必须显式映射。
- **责任分工：**同学 4 负责 PT→ONNX、导出命令、schema、固定参考输入和 PT 参考输出；同学 6 负责 ONNX Runtime、一致性验证、ONNX→OM、ACL 和 310B benchmark。
- **验收：**`python -m pytest -q tests/test_collaboration_docs.py tests/test_model_registry.py`，再运行全量 pytest。
- **拒绝条件：**新增重复规范；手写另一套类别顺序；把 CPU、ORT 或 ATC 模板写成真实 310B 结果。

### [#16 W2-S2-02：构建 canonical IR/SAR YOLO 训练视图](https://github.com/LH-star/XA-202601-agent-demo/issues/16)

- **排期决定：**已完成；历史状态为“开放，优先实施”，该任务只负责解除 #17/#18 的数据入口阻塞，现已由 canonical IR/SAR sensor views 完成该职责。
- **负责人：**同学 2；难度中；预计 1–2 个工作日。
- **依赖：**`artifacts/yolo_dataset`、`docs/base_split_manifest.csv`、`base_split_v1`。
- **代码落点：**`tools/build_sensor_yolo_views.py`、`tests/test_sensor_yolo_views.py` 和 `data_pipeline/README.md`。
- **固定视图：**`artifacts/yolo_dataset/views/ir/dataset.yaml`，IR：380 / 77 / 83；`artifacts/yolo_dataset/views/sar/dataset.yaml`，SAR：160 / 27 / 23；另一传感器数量必须为 0。
- **必须交付：**工具和专项测试；两个只含 canonical 图像路径列表的 sensor views；重复运行输出一致；image/label stem 一一对应；Windows 不同仓库安装目录可运行。
- **边界：**不复制或重分原图，不复制或修改 label，不写个人绝对路径；增强候选和排除清单属于 #33。
- **验收：**`python -m pytest -q tests/test_sensor_yolo_views.py tests/test_dataset_split.py tests/test_data_bootstrap.py`，再运行全量 pytest。
- **拒绝条件：**手工建立子集；改变 label/split；sensor 数量不一致；只有本地 YAML 而无生成工具；提交生成数据到 Git。

### [#33 W3-S2-01：生成分模态增强候选并维护排除清单](https://github.com/LH-star/XA-202601-agent-demo/issues/33)

- **排期决定：**已关闭并收口；历史状态为“暂缓，GitHub Issue 已关闭”。raw 检测基准已完成，现有 CLAHE/denoise/sharpen 与分模态参数预设足以记录候选结论，不再为了完成度扩大增强搜索。
- **负责人：**同学 2；难度中；预计 2–4 个工作日。
- **依赖：**`W2-S2-01` canonical split、本地 `artifacts/yolo_dataset` 和现有图像处理 preset。
- **已有基础：**三档 denoise preset、IR/SAR 独立 mode、候选数据集生成、manifest/report 复制和标签保护。
- **必须交付：**denoise light/medium/strong；IR raw+SAR denoise；label SHA256 不变；image-label stem 对应；每个版本的 `augmentation_report.md`；`docs/excluded_samples.csv`。
- **边界：**不覆盖 raw；不假设 IR/SAR 配准；CLAHE/sharpen 不作为主方向；没有排除样本时 CSV 保留表头和 0 行，不虚构原因。
- **验收：**运行四条候选数据集生成命令；`python -m pytest -q tests/test_data_engineering_manifests.py tests/test_dataset_split.py tests/test_data_bootstrap.py`，再运行全量 pytest。
- **拒绝条件：**改变 label/split；只交增强截图；候选处理反向阻塞 raw baseline；提交生成图片到 Git。

### [#17 W2-S4-01：训练并交付 IR 检测基线 det_ir](https://github.com/LH-star/XA-202601-agent-demo/issues/17)

- **启动条件：**依赖 #16 的 IR view；视图未验收前不得正式训练。
- **负责人：**同学 4；难度高；数据入口就绪后预计 3–4 个工作日。
- **依赖：**#16 的 `artifacts/yolo_dataset/views/ir/dataset.yaml`；缺失时标记 `blocked by #16`，不得自行重分。
- **固定数据：**IR train/val/test=380/77/83，三个 split 中 SAR=0，raw 为主基准。
- **已有基础：**`detection/yolo_backend.py`、`detection/postprocess.py`、`pipeline/factory.py` 和 registry loader。
- **代码落点：**`detection/configs/det_ir_v1.yaml`、训练/评估入口或完整 CLI 配置、正式 adapter 测试、`docs/metrics/det_ir_v1.json`、README。
- **必须交付：**配置与完整命令；固定 IR test=83 的 Precision/Recall/mAP50，以及辅助 mAP50-95；权重共享位置、model/version、SHA256；runtime `detector_id=det_ir`；原图 `xyxy_pixels`；Pipeline 注入；PT→ONNX 交付信息。
- **计分口径：**比赛分档使用 mAP50；mAP50-95 继续记录，但只作为模型定位和跨版本诊断指标。
- **验收：**`python -m pytest -q tests/test_yolo_backend.py tests/test_detection_model.py tests/test_pipeline_factory.py tests/test_pipeline_v1.py`，再运行全量 pytest 和固定 IR test 评估。
- **拒绝条件：**全部 750 张混合集指标；官方 `yolov8n.pt` 或猫图；只有截图/1 epoch smoke；无权重 SHA256；根目录临时脚本；resize 坐标未恢复。

### [#18 W2-S4-02：训练并交付 SAR 检测基线 det_sar](https://github.com/LH-star/XA-202601-agent-demo/issues/18)

- **启动条件：**依赖 #16 的 SAR view；视图未验收前不得正式训练。
- **负责人：**同学 4；难度高；数据入口就绪后预计 3–4 个工作日。
- **依赖：**#16 的 `artifacts/yolo_dataset/views/sar/dataset.yaml`；缺失时标记 `blocked by #16`。
- **固定数据：**SAR train/val/test=160/27/23，三个 split 中 IR=0，先完成 raw 主基准。
- **代码落点：**`detection/configs/det_sar_v1.yaml`、训练/评估入口或完整 CLI 配置、正式 adapter 测试、`docs/metrics/det_sar_v1.json`、README。
- **必须交付：**固定 SAR test=23 指标；权重共享位置、model/version、SHA256；runtime `detector_id=det_sar`；原图坐标；Pipeline 注入；PT→ONNX 交付信息。
- **计分口径：**比赛分档使用 mAP50；mAP50-95 继续记录，但只作为辅助诊断指标。
- **候选对比：**SAR denoise 只能在 raw 完成后比较，并保持 split、初始化、epochs、imgsz 和评估口径一致。
- **验收：**与 #17 相同的代码边界测试，再运行全量 pytest 和固定 SAR test 评估。
- **拒绝条件：**750 张混合集指标；只有截图；用官方权重冒充；无 raw 基准；denoise 对比口径不同；绕过 Router/adapter。

### [#21 W2-S3-01：训练并交付四场景图像分类 baseline](https://github.com/LH-star/XA-202601-agent-demo/issues/21)

- **排期决定：**已完成；正式训练、固定 test、权重 SHA256、PT/ONNX、CPU 对齐和后续 formal Pipeline 注入均已有可追踪证据。
- **负责人：**同学 3；难度高；预计 4–7 个工作日。
- **依赖：**#13、`docs/scene_manifest.csv`、`base_split_v1`。
- **已有基础：**`MultiModalManifestDataset(mode="classification", transform=...)`、reference scene baseline 和 `PipelineComponents`。
- **代码落点：**`scene_understanding/model.py`、`train.py`、`evaluate.py`、`adapter.py`、`configs/scene_v1.yaml`、`tests/test_scene_model.py`、`docs/metrics/scene_v1.json`。
- **必须交付：**固定 test=106 的 Accuracy、Macro-F1、混淆矩阵、sensor×scene 指标；权重/version/SHA256；像素 SceneAnalyzer；防 metadata/文件名泄漏测试。正式 Pipeline 注入由 `W3-S1-01` 使用本资源完成。
- **隐藏测试约束：**最终文件名会屏蔽标识；正式预测不得依赖文件名、目录、manifest 标签或 `FrameMeta.scene_label`。`sensor_type` 只能来自明确的采集元数据或像素识别结果，来源不可用时返回 `UNKNOWN`。
- **预处理：**Dataset 默认返回 RGB PIL image，正式训练必须通过可选 `transform` 明确 ToTensor、归一化和 resize。
- **后续场景描述：**本任务先交付可信的四类像素分类与质量输入；`W3-S3-03` 再把结构化场景、置信度和质量属性生成可审计的场景描述，不在本任务创造天气标签。
- **部署对接：**提供 ONNX 导出信息供 #23 使用，但在没有 ONNX 样例时不把部署实测作为场景模型训练本身的完成证明。
- **验收：**运行训练和固定 test CLI；`python -m pytest -q tests/test_scene_model.py tests/test_pipeline_factory.py`；再运行全量 pytest。
- **拒绝条件：**从文件名、目录或 metadata 推断 scene；test 参与训练/调参；只交 notebook/截图；创造新场景标签。

### [#22 W2-S5-01：实现无旧基础样本类别增量 baseline](https://github.com/LH-star/XA-202601-agent-demo/issues/22)

- **排期决定：**通用算法、配置和代理 smoke 已完成。R2 `datasets_r2_inc_train` 已到达并审计，已固定 six-class 映射；修复后的 IR/SAR GPU 重训候选已通过饱和门禁，正式 New-mAP50/KRR 等待后续官方测试集。
- **负责人：**同学 5；难度高；算法骨架已完成；R2 Round 1 的 GPU 训练与收敛记录预留 5–7 个工作日，后续官方测试集到达后再完成指标评估。
- **依赖：**#14、#34，以及 #17/#18 至少一个可复现 base detector。依赖未满足时可用明确标记的代理类别划分验证代码，但不得登记成比赛正式指标。
- **比赛边界：**增量阶段不得读取 base 图像或标签，不建立旧基础样本 replay buffer；以已登记 base checkpoint 为起点，扩展类别输出并使用新类监督与 KD/LwF，必要时评估不保存旧样本的 EWC。
- **待确认边界：**旧类原型、特征摘要、Fisher 信息和之前增量轮次数据能否保留，必须等待组委会书面答复；未确认前正式路线不依赖这些资源。
- **多轮增量：**每轮显式登记 `incremental_round_n`、新增 class IDs、数据版本、base/candidate 模型版本和随机种子；每轮训练输入只能来自当轮规则允许的增量数据。
- **代码落点：**`incremental/train_incremental.py`、`incremental/distillation.py`、`incremental/evaluate.py`、`incremental/evaluator.py`、`incremental/configs/no_old_data_v1.yaml` 和专项测试。
- **必须交付：**输出头扩展；冻结 teacher/base 权重；KD/LwF baseline；old mAP50 before/after、KRR、New-mAP50、更新时间、迭代次数与收敛记录；结构化晋级或拒绝；候选权重 SHA256。
- **#22 本轮关闭条件：**使用明确标记的代理类别划分完成输出头扩展、无旧样本 KD/LwF、Evaluator、指标计算与晋级测试；代理结果只能证明算法链路可运行，不得登记为比赛正式结果。
- **后续正式验收：**正式官方增量指标由 `W3-S5-01` 验收；IR/SAR 重训候选已冻结哈希，后续只在官方测试集报告 New-mAP50、KRR、更新时间和收敛记录，再决定是否晋级。
- **KRR：**按 `old_map_after / old_map_before` 计算，KRR 允许大于 1；零分母与非有限值必须明确失败。
- **验收：**运行无旧数据训练和固定版本评估；`python -m pytest -q tests/test_incremental_manifest.py tests/test_incremental_training.py tests/test_incremental_evaluator.py tests/test_pipeline_v1.py`；再运行全量 pytest。
- **拒绝条件：**读取 base 图片/标签；把代理实验冒充正式结果；test 泄漏；只有最终 mAP；使用 `bool consider()` 替代结构化结果；逐帧在线训练。

### [#23 W2-S6-01：实现 ONNX 检查与 CPU 推理验证工具](https://github.com/LH-star/XA-202601-agent-demo/issues/23)

- **排期决定：**已完成；历史执行方式为“重开，先用 toy/正式 ONNX 并行开发”，目前 toy 与四个正式模型的 ONNX 检查、ORT CPU 对照、报告和 ATC dry-run 门禁均已交付。
- **负责人：**同学 6；难度中；预计 2–3 个工作日。
- **依赖：**#15；无正式模型时使用明确标记的 toy model 开发，随后必须使用同学 3/4/5 的正式 ONNX 重新验收。
- **代码落点：**`deployment/check_onnx.py`、必要的 ORT backend/reporting 和 `tests/test_deployment_backend.py`、`tests/test_deployment_benchmark.py`。
- **必须交付：**适用于场景、决策、检测和增量候选模型的文件/SHA256/opset/schema/dynamic axis 检查；ORT CPU warmup/measured；PT/ONNX 同输入比较或不可比较原因；标准 JSON/Markdown 报告；失败退出码；ATC 参数模板。
- **序列化与命名：**JSON 不允许 NaN/Infinity，使用 `allow_nan=False` 或等价保护；CPU 报告使用 `backend=onnxruntime_cpu`，不得标注为 310B。
- **验收：**运行 `python -m deployment.check_onnx ...`；`python -m pytest -q tests/test_deployment_backend.py tests/test_deployment_benchmark.py`；再运行全量 pytest。
- **拒绝条件：**只有 Netron/命令截图；toy 结果冒充正式模型；ORT CPU 冒充 310B；错误仍返回成功；报告缺少版本、SHA256、backend 或环境。

## 统一任务执行卡

### 每日执行节奏

接口和工具 Issue 通常控制在 2–4 个工作日，正式训练和增量实验通常需要 4–7 个工作日；不为每天单独创建 Issue。预计工期不包含等待他人资源、排队使用 GPU 或等待昇腾硬件的时间。

```text
Day 0：同步 develop、确认依赖、初始化数据、运行基线测试
Day 1：完成最小可运行实现或最小训练
Day 2：完成测试、固定 test 评估、指标和错误路径
Day 3：整理配置、复现命令、资源摘要、README 状态并提交 PR
```

成员可以按任务实际复杂度调整日期，但不得跳过测试、固定数据验证和资源追踪。

## 验收命令是什么意思

Issue 中必须逐条写明命令的证明范围。命令成功不等于整个任务完成，也不能用接口测试代替模型效果。

| 验收类型 | 能证明什么 | 不能证明什么 |
| --- | --- | --- |
| 专项 pytest | 当前模块的 Contract、边界条件、异常处理和回归用例通过 | 不能证明真实模型精度、数据分布合理或硬件性能达标 |
| 全量 pytest | 本次修改没有破坏仓库中已覆盖的公共功能 | 不能证明未被测试覆盖的功能正确，也不能证明比赛指标 |
| 训练 smoke | 数据读取、前向、反向、优化器和权重保存最小链路可运行 | 不能证明模型收敛或精度达到要求 |
| 固定 test 评估 | 在冻结 split 和指定权重上得到可比较的 Accuracy、Macro-F1、mAP 等指标 | 不能证明换数据、换 seed 或换预处理后仍保持同样结果 |
| manifest/SHA256 检查 | 数据文件集合、划分、标签和模型资源与约定版本一致 | 不能证明标签语义正确或模型有效 |
| Pipeline 集成测试 | 正式适配器可通过统一接口注入，frame/trace、路由和输出链路正确 | 不能证明每个内部模型已经达到比赛效果 |
| ONNX Runtime | ONNX 可加载、schema 合法、CPU 推理可运行，并可与 PT 做一致性比较 | 不能证明 ATC 一定转换成功，也不能代表昇腾 310B 性能 |
| ATC | 指定 CANN、opset 和 `soc_version` 下 ONNX 可转换为 OM | 不能证明 OM 已在真实设备正确运行 |
| ACL/310B benchmark | OM 在真实 310B 上完成推理，并得到 warmup 后延迟、P95 和 FPS | 不能把模拟器、CPU 或 ONNX Runtime 数据写成 310B 实测 |

所有模型效果结论必须引用固定 test 评估；所有硬件性能结论必须引用真实设备日志。专项 pytest 和全量 pytest 都通过，仍不等于模型训练、ONNX 转换或板端部署已经完成。

### 每日进度回复

成员每天在自己的 GitHub Issue 下回复：

```markdown
### YYYY-MM-DD 进度

完成：
- （填写）

证据：
- commit:
- 测试命令与结果:
- 指标或输出位置:

当前问题：
- 暂无 / 具体问题

下一步：
- （填写）
```

### 阻塞与错误上报

不得只发送截图或“运行不了”。在 Issue 中提交：

````markdown
### 当前阻塞

阻塞类型：数据 / Contract / 模型资源 / 环境 / 硬件 / Git

完整执行命令：
```powershell
# 可复制命令
```

完整错误日志：
```text
# 从错误开始到结束，不只保留最后一行
```

环境：
- branch / commit:
- Python / PyTorch:
- CUDA 或 CANN:
- data_version:
- model_id / model_version:

已经尝试：
1.

需要谁提供什么：
- （填写）
````

统一处理原则：

| 问题 | 处理 |
| --- | --- |
| 数据 SHA256 或文件集合不一致 | 停止任务并联系同学 2，不重新划分或改 manifest |
| Contract/Schema 不匹配 | 保留期望值、实际值和完整错误，不自行修改 `common/` |
| 测试失败 | 不勾选完成，不把 PR 标记为 Ready |
| 模型无法加载 | 核对模型共享位置、SHA256、`model_id/version` 和依赖版本 |
| PT/ONNX 输出不一致 | 使用同一输入保存差异，由模型负责人修正导出或预处理 |
| ATC 转换失败 | 记录完整命令、CANN、opset、`soc_version` 和转换日志 |
| Git 冲突 | 不强推、不 `reset --hard`，按协作规范同步 `origin/develop` |
| 缺少前置产物 | 添加 `blocked`，明确上游 Issue 和需要的文件/字段 |

### Definition of Done

```text
[ ] 当前 Issue 的输入资源和依赖已经核对
[ ] 只修改允许范围内的代码、测试和必要文档
[ ] 使用固定 data_version、split 和 classes
[ ] 公共 Contract 未被复制或私自修改
[ ] 模块测试与全量 pytest 通过
[ ] 指标、配置和复现命令已经记录
[ ] 模型共享位置、model_id/version 和 SHA256 已记录（无模型则注明不适用）
[ ] 未提交原始数据、权重、runs、artifacts、缓存或个人绝对路径
[ ] 模块 README 状态与真实实现一致
[ ] PR 目标为 develop，正文包含 Closes #<Issue 编号>
[ ] 同学 1 和直接上下游完成审核
```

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
- `依赖阻塞`：等待明确上游产物，但可以先实现契约 Mock；
- `暂缓`：负责人主动暂停排期，保留范围和依赖，后续重开，不计为完成。

## 2. 同学 3–6 岗位接口与验收卡

以下任务卡用于定义任务边界和提交 PR。模块 README 说明代码用途，本节记录任务范围与验收口径；实时负责人、进度、阻塞和关闭状态只在 GitHub Issues 维护。

### 同学 3：场景认知与决策交付卡

**代码边界：**正式实现写入 `scene_understanding/` 和 `decision/`，测试写入 `tests/test_scene_model.py`、`tests/test_decision_model.py` 等对应文件。不得修改 `common/` 中的公共类型、`pipeline/v1_controller.py`、数据 split 或检测器实现。

**必须实现的接口：**

```python
SceneAnalyzer.analyze(item: ImageInput, trace_id: str) -> SceneResult
QualityEstimator.assess(item: ImageInput, trace_id: str) -> QualityResult
DecisionEngine.plan(scene: SceneResult, quality: QualityResult) -> StrategyResult
```

**输入输出限制：**`SceneResult.scene_label` 只能是 `air / sea / urban / forest / unknown`，`sensor_type` 只能是 `IR / SAR / UNKNOWN`；晴天、雾天、雨天、遮挡和干扰不能伪装成监督标签。质量分数必须是 `[0, 1]` 内有限值。`StrategyResult.detector_id` 只是请求值，Decision 不解析 Router，也不运行检测器；所有在线结果必须保持同一 `frame_id` 和 `trace_id`。

**资源与报告：**权重放在 `artifacts/models/scene/<model_id>/`，Git 提交训练配置、类别来源、数据版本、混淆矩阵、Macro-F1、按 `sensor×scene` 的指标和复现命令。正式模型登记到 `configs/model_registry.yaml`，不得登记个人电脑绝对路径。

**当前任务与依赖：**先运行 `tools.bootstrap_local_data` 初始化 `base_split_v1`，完成并验收 `W1-S3-01`。`W2-S3-01` 已重开，当前先完成像素场景分类 baseline；之后进入 `W3-S3-01` 轻量可部署决策策略模型 v1、`W3-S3-02` 策略消融和 `W3-S3-03` 场景描述输出。决策模型的监督来自 train/val 上固定候选策略的检测收益，不使用 test 生成标签；规则策略只作为 fallback。

**验收命令：**

```powershell
python -m pytest -q tests/test_scene_model.py tests/test_decision_model.py tests/test_pipeline_factory.py
python -m pytest -q
```

验收必须覆盖合法四类场景、`unknown`、IR/SAR、有限置信度、合法策略、非法输出拒绝和同一组件通过 `PipelineComponents` 注入后的单图运行。

**PR 必交：**实现代码、测试、训练/推理配置、指标摘要、模型注册条目示例、复现命令、模块 README 状态更新；PR 中写明模型文件共享位置、SHA256、数据版本和仍未完成事项，不提交大权重。

**同学 1 集成：**交付实现类的导入路径、构造参数、`model_id/model_version`、依赖版本和最小实例化示例。同学 1 只在正式装配入口替换 `scene_analyzer`、`quality_estimator` 和 `decision_engine`，不修改模型内部逻辑。

**reference 边界：**现有文件名/元数据场景分析、统计质量评估和规则决策只用于接口联调、CI 与可解释 fallback，不能作为正式分类精度。正式实现完成固定 test split 评估、资源登记、契约测试和 Pipeline 注入后，才可停止默认使用对应 reference。

### 同学 4：目标检测交付卡

**代码边界：**正式训练、推理、后处理和导出代码写入 `detection/`，测试写入 `tests/test_detection_model.py` 或扩展 `tests/test_yolo_backend.py`。不得修改公共 Contract、数据 split、Decision 逻辑或增量训练代码。

**必须实现的接口：**

```python
Detector.detector_id: str
Detector.detect(item: ImageInput, request: DetectionRequest) -> DetectionResult
```

**输入输出限制：**Detector 只接收 `ImageInput + DetectionRequest`，不得接收完整 `StrategyResult`。`detector_id` 必须是稳定 ID，并与 `PipelineComponents.detectors` 的字典键一致。`boxes / scores / labels` 长度一致；框必须映射回原图 `xyxy_pixels`，不能输出 resize 后坐标；空检测返回空 tuple，不返回 `None` 或后端私有对象。

**资源与报告：**`det_ir`、`det_sar` 和可靠默认模型分别放在 `artifacts/models/detection/<model_id>/`。Git 提交 YOLO 配置、类别文件来源、数据版本、Precision/Recall/mAP50/mAP50-95、按传感器指标、ONNX 导出说明和复现命令，并在模型注册表记录 SHA256 与 backend。

**导出责任：**同学 4 负责把自己的 PyTorch 权重按固定预处理和后处理导出为 ONNX，并交付导出命令、opset、输入输出名、shape、dtype、固定参考输入和 PT 参考输出；同学 6 负责 ONNX Runtime 与 PT/ONNX 一致性验证、ATC 转换、OM、ACL 和 310B benchmark。模型结构、导出或一致性结果存在问题时，由模型负责人根据同学 6 的检查报告修正。

**当前任务与依赖：**先等待 #16 生成统一 sensor views：IR 使用 `artifacts/yolo_dataset/views/ir/dataset.yaml`，数量为 380/77/83 且 SAR=0；SAR 使用 `artifacts/yolo_dataset/views/sar/dataset.yaml`，数量为 160/27/23 且 IR=0。视图缺失时标记 `blocked by #16`，不得自行筛选、复制或重新随机划分。随后完成 `W2-S4-01`、`W2-S4-02` 的独立 IR/SAR baseline，再完成 `W3-S4-01` PT/ONNX/OM 后处理与原图坐标一致性。只有模型配置声明 `postprocess.nms=host` 时才在模型外执行 NMS，避免重复后处理。所有对比使用同一 canonical split；raw 为主基准，#33 的 denoise 只作为候选，不默认替换 raw，也不阻塞 raw baseline。

**验收命令：**

```powershell
python -m pytest -q tests/test_yolo_backend.py tests/test_detection_model.py tests/test_pipeline_v1.py
python -m pytest -q
```

验收必须覆盖正常检测、空检测、原图坐标边界、类别 ID、阈值传递、IR/SAR 独立实例、未知 detector 请求和后端可恢复失败时的 Pipeline fallback 追踪。

**PR 必交：**实现与测试、训练/推理/导出配置、指标 CSV 或 Markdown、可视化样例路径、模型注册条目示例、复现命令和 README 状态更新；权重与 `runs/` 不提交 Git。

**同学 1 集成：**交付每个 Detector 的导入路径、构造参数、稳定 `detector_id`、权重 SHA256、backend 和最小实例化代码。同学 1 将实例注册到 `PipelineComponents.detectors`，并配置 `default_detector_id` 验证 requested/resolved ID 与 fallback 原因。

**reference 边界：**亮区检测器仅验证 Detection Contract、空结果和路由；同一个 reference 模拟出的 `baseline / det_ir / det_sar` 不代表三套正式模型。三个正式检测器完成指标、登记、坐标恢复和 fallback 集成前，不得删除默认 reference 联调能力。

### 同学 5：增量学习交付卡

**代码边界：**在线选样、无旧基础样本的离线增量训练、KD/LwF/EWC 和评估代码写入 `incremental/`，测试写入 `tests/test_incremental_selector.py`、`tests/test_incremental_training.py`、`tests/test_incremental_evaluator.py`。不得修改基础检测训练、原始数据、Pipeline 调用顺序或部署 backend。

**必须实现的接口：**

```python
IncrementalSelector.select(item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult
IncrementalEvaluator.evaluate(base_model_version: str, candidate_model_version: str, stage: str) -> IncrementalEvaluationResult
```

**输入输出限制：**在线 Selector 只判断样本是否进入候选池，返回 `selected`、稳定 reason code 和 `[0, 1]` 不确定度；不得在逐帧 Pipeline 中训练。离线 Evaluator 返回 old mAP50 before/after、KRR、New-mAP50、更新时间、晋级结论和拒绝原因；不得退化成 `consider() -> bool`，也不得放入 `PipelineResult`。

**资源与报告：**候选模型放在 `artifacts/models/incremental/<model_id>/`。Git 提交阶段配置、随机种子、base/candidate 版本、每轮增量样本清单摘要、New-mAP50/KRR、更新时间、迭代次数、收敛记录、晋级门槛和 KD/LwF 消融报告；不得保存或使用 base 图像/标签 replay buffer。

**当前任务与依赖：**`W1-S5-01` 数据阶段协议和 `W2-S5-01` 通用 KD/LwF 已完成。R2 Round 1 已由同学 2 审计并显式登记 `incremental_round_1`：IR 100、SAR 40，新增类为 4 patrol_boat 和 5 armored_vehicle。首轮 IR/SAR GPU 候选因新类别 bias 初始化错误打满 `max_det=300`，已拒绝；PR #59 修复后的重训候选已通过交接、权重加载和 140 张训练图饱和门禁。没有后续官方测试集前不得发布正式 New-mAP50/KRR，不得登记或接入候选。增量阶段不得读取 base 图像或标签。

**验收命令：**

```powershell
python -m pytest -q tests/test_incremental_selector.py tests/test_incremental_evaluator.py tests/test_pipeline_v1.py
python -m pytest -q
```

验收必须覆盖选中/不选中、稳定 reason、候选可追溯、晋级/拒绝、指标有限值、版本身份和“在线 Pipeline 不调用 Evaluator”。

**PR 必交：**Selector/Evaluator、无旧数据训练实现、测试、阶段配置、指标与消融摘要、模型版本记录、复现命令和 README 状态更新；候选权重和受限数据不提交 Git。

**同学 1 集成：**只交付在线 Selector 的导入路径、构造参数和版本，供 `PipelineComponents.incremental_selector` 注入；Evaluator 的命令、输入版本和结构化结果交给同学 1 做离线晋级审查，不接入逐帧 Pipeline。

**reference 边界：**当前 metadata buffer 只验证在线结构化选样，不代表 KD/LwF/EWC、New-mAP 或 KRR 已完成，也不能作为旧基础样本 Replay。正式 Selector 接入后可停止默认使用该 buffer；Evaluator 完成不自动意味着在线 reference 必须删除。

### 同学 6：部署与工程化交付卡

**代码边界：**ONNX/OM 转换、模型检查、CANN/ATC/ACL、板端程序和 benchmark 写入 `deployment/`，测试写入 `tests/test_deployment_backend.py`、`tests/test_deployment_benchmark.py`。不得修改训练算法、场景/检测策略、数据标签或 split。

**必须实现的接口：**Contracts v1 当前不冻结统一部署 backend Protocol。部署适配器必须在对应 `SceneAnalyzer` 或 `Detector` 内把 ONNX/OM 私有输出转换为公共结果；离线设备评估返回 `DeploymentBenchmarkResult`，不得把 ACL 缓冲区传给 Pipeline。若确需新增 Protocol，必须先提交独立契约 PR，由同学 1 和直接上下游评审。

**输入输出限制：**逐帧结果继续使用原模块 Contract，阶段耗时由 Pipeline 汇总为 `DeploymentTimingResult`。离线 benchmark 必须记录 backend、模型版本、warmup 次数、measured 次数、平均/P95 延迟和端到端 FPS；所有数值必须有限。CPU、ONNX Runtime 和昇腾 310B 数据必须分开标注，未上板不得声称 310B 实测。

**资源与报告：**ONNX/OM 和设备侧资源放在 `artifacts/models/deployment/<model_id>/` 或对应模型目录，Git 提交导出配置、输入输出 schema、opset、ATC 命令模板、环境版本、SHA256、benchmark JSON/CSV 和设备测试说明。

**当前任务与依赖：**`W1-S6-01`、`W2-S6-01` 与 `W3-S6-01` 已完成。基础四模型（Scene、Decision、IR Detector、SAR Detector）已完成真实 Ascend310B4 的 ATC、OM、ACL 与正式 Pipeline 验收；后续仅对增量候选重跑同一资源登记、语义一致性与 benchmark 流程。Pipeline 已有阶段计时，不再另建一套 Timer。

**责任分界：**PT→ONNX 由模型负责人完成；同学 6 验证 ONNX 是否符合交付规范，并负责 ONNX→OM 与 ACL/310B。没有正式 ONNX 时可以使用明确标记的 toy model 开发检查工具，但不得把 toy model 结果登记成正式模型结果。

**验收命令：**

```powershell
python -m pytest -q tests/test_deployment_backend.py tests/test_deployment_benchmark.py tests/test_pipeline_v1.py
python -m pytest -q
```

验收必须覆盖模型可加载、输入输出 schema、私有输出适配、warmup/测量口径、有限耗时、空结果和 backend 失败；有硬件时附实际 ATC/ACL 命令及设备日志摘要。

**PR 必交：**导出/检查/benchmark 代码、测试、环境与转换配置、benchmark 结果、模型资源摘要、复现命令和 README 状态更新；ONNX/OM 大文件、设备缓存和日志全集不提交 Git。

**同学 1 集成：**交付 backend 适配器导入路径、构造参数、模型版本、设备/运行时依赖、CPU fallback 和最小实例化示例。同学 1 负责把适配器装配到正式入口并核对 Pipeline 阶段耗时，不把设备细节写入控制器。

**reference 边界：**CPU/mock 只能用于 CI 与接口联调。基础四模型的 `ascend310b4_acl` backend 已通过一致性测试、资源登记、设备实测和 Pipeline 装配；增量候选 OM/ACL 仍必须单独通过同一验收，不能借用基础模型结果登记为完成。

## 3. 第 1 周：冻结接口、数据清单和最小 baseline

目标：所有岗位知道输入输出，数据清单冻结，CPU MVP 链路可运行。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W1-S1-01` | 同学 1 | Contracts v1 已完成：冻结公共契约和错误语义 | 无 | `docs/module_contracts.md`、契约变更流程 | `python -m pytest -q tests/test_contracts_v1.py tests/test_errors.py` | 已完成 |
| `W1-S2-01` | 同学 2 | 生成原始数据审计清单 | 原始数据、classes.txt | `artifacts/data_manifest.csv`、`docs/label_check_report.md` | 750 图、750 标签、2957 框、无 fatal issue | 已完成 |
| `W1-S3-01` | 同学 3 | 场景与质量接口 baseline | 场景 manifest、公共契约 | Scene/Quality Mock 与 baseline 调用 | 单图返回合法 SceneResult 和 QualityResult | 已完成 |
| `W1-S4-01` | 同学 4 | YOLO 最小训练和推理链路 | raw dataset.yaml | smoke 权重、配置、`DetectionResult` 示例 | 一轮训练完成，权重可被 `YoloDetector` 加载 | 已完成 |
| `W1-S5-01` | 同学 5 | 冻结 base/incremental 数据协议 | incremental manifest | stage、版本和指标字段定义 | base_train/base_val/base_test 均可读取 | 已完成 |
| `W1-S6-01` | 同学 6 | 完成 ONNX 模型交付规范 | 最新 Contracts 和模型接入指南 | `deployment/export_onnx_spec.md` | 写明输入名、shape、dtype、opset、预处理、后处理和责任边界 | 已完成 |

推荐分支：

```text
docs/contracts-v1
feat/data-audit
feat/scene-quality-baseline
feat/detection-smoke
docs/incremental-protocol
docs/onnx-export-spec
```

## 4. 第 2 周：冻结 split，形成场景与检测正式模型入口

目标：数据 split 不再随意变化；Scene、IR Detector、SAR Detector 和无旧基础样本类别增量训练骨架都有可运行入口。IR/SAR Detector 是同一功能的两个模型实例，不能单独凑成三个不同功能模型。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W2-S1-01` | 同学 1 | CPU V1 reference Pipeline 已完成 | W1-S1-01、各模块 reference | Pipeline Controller、trace_id、结构化结果 | 单图输出标准 V1 JSON，reference 不代表正式模型指标 | 已完成 |
| `W2-S1-02` | 同学 1 | 对齐比赛评分契约与三模型验收 | 比赛方案、Contracts v1 | KRR 修复、场景描述方案、三模型门禁和待确认清单 | KRR>1 合法、零分母失败、契约/Schema/测试一致 | 已完成 |
| `W2-S2-01` | 同学 2 | 冻结防泄漏 canonical split 和本地 bootstrap | W1-S2-01 | `base_split_v1`、相对路径 manifest、dataset.yaml、SHA256 | 任意成员本地生成 train/val/test=540/104/106，group 无交叉 | 已完成 |
| `W2-S2-02` | 同学 2 | 构建 canonical IR/SAR YOLO 训练视图 | W2-S2-01 | sensor-only YAML/TXT 生成工具与测试 | IR=380/77/83、SAR=160/27/23，重复运行一致 | 已完成 |
| `W2-S3-01` | 同学 3 | 训练四类场景分类 baseline | W1-S3-01、W2-S2-01 | 模型、config、混淆矩阵、Macro-F1 | 独立 test split 评估，按 sensor×scene 报告 | 已完成 |
| `W2-S4-01` | 同学 4 | 训练 `det_ir` baseline | W2-S2-01、#16 IR view | det_ir 权重、config、IR mAP 表 | IR test=83 指标、SHA256、PT/ONNX 和复现命令完整 | 本地已完成 |
| `W2-S4-02` | 同学 4 | 训练 `det_sar` baseline | W2-S2-01、#16 SAR view | det_sar 权重、config、SAR mAP 表 | SAR test=23 指标、SHA256、PT/ONNX 和复现命令完整 | 本地已完成 |
| `W2-S5-01` | 同学 5 | 无旧基础样本类别增量 baseline | W1-S5-01、W2-S1-02、基础检测器 | 输出头扩展、KD/LwF、训练入口、版本记录 | 不读取 base 图像/标签；输出 old mAP50 before/after、KRR、New-mAP50 | GPU 重训候选已通过实现与饱和门禁；待官方测试集计算 New-mAP50/KRR |
| `W2-S6-01` | 同学 6 | ONNX 检查脚本 | W1-S6-01；toy 或正式 ONNX | `deployment/check_onnx.py` | ONNX 可加载、schema/推理/错误报告可验收 | 已完成 |

## 5. 第 3 周：决策、独立增强、增量蒸馏和部署 backend

目标：把“场景认知模型→任务决策模型→目标检测模型”变成至少三个不同功能模型组成的正式链路，补齐端到端 backend 和可审计场景描述。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W3-S1-01` | 同学 1 | Contracts v1 正式组件装配 | W2-S1-01/02、W2-S3-01、W2-S4-01/02、W3-S3-01 | 正式 factory、registry、fallback、阶段日志 | 三个不同功能模型真实执行；记录 requested/resolved detector 与 fallback 原因 | 已完成 |
| `W3-S2-01` | 同学 2 | 生成分模态增强候选并维护排除清单 | W2-S2-01 | 增强报告、`excluded_samples.csv` | 标签 hash 不变、参数可追溯；不阻塞 raw 检测 baseline | 已关闭：候选研究已收口，不替换 raw |
| `W3-S3-01` | 同学 3 | 轻量可部署决策策略模型 v1 | W2-S3-01、W2-S4-01/02 | 决策树/小型 MLP、StrategyResult、ONNX、规则 fallback | train/val 收益生成策略监督；test 不生成标签；可注入 Pipeline | 已完成：候选未晋级，规则策略保留 |
| `W3-S3-02` | 同学 3 | 固定策略 vs 决策策略消融 | W3-S3-01、W2-S4-01/02 | `docs/metrics/strategy_ablation_v1.json`、运行 CSV | 同一 test split、同检测权重完成对比 | 本地完成：`rule_decision_v1` mAP50 `0.720158`，`decision_v1` `0.704986`；不晋级且不在 test 上调参 |
| `W3-S3-03` | 同学 3 | 场景描述输出与示例分析 | W2-S1-02、W2-S3-01、QualityResult | 可审计场景描述、unknown 语义、样例报告 | 不虚构天气标签；描述可回溯到结构化字段 | 已完成 |
| `W3-S4-01` | 同学 4 | PT/ONNX/OM 后处理与原图坐标一致性 | W2-S4-01/02 | 后处理配置、坐标恢复、可视化与跨 backend 对照 | 输出原图 `xyxy_pixels`；仅配置为 host 时执行 NMS | 已完成：IR/SAR Detector 已完成 PT/ONNX/OM、原图坐标恢复、语义后处理对齐与 Ascend310B4 ACL 验收 |
| `W3-S5-01` | 同学 5 | 无旧数据 KD/LwF 优化 | W2-S5-01、官方多轮增量数据 | distillation、候选版本和消融表 | 与无蒸馏 baseline 使用同一增量轮次比较 | 实现完成：等待官方增量测试集评估 |
| `W3-S6-01` | 同学 6 | ONNX Runtime CPU backend、benchmark 与 Pipeline 计时接入 | W2-S6-01、W3-S1-01 | ORT backend、benchmark、Scene/Decision/Detector adapter 与计时接入 | 平均/P95/FPS 与环境可追溯，不重复实现 Pipeline Timer | 已完成：CPU ONNX 与基础四模型 Ascend310B4 ACL backend 均已接入；增量候选仍留给 W4-S6-02 |

`W3-S1-01` 发布前必须至少具备正式 Scene adapter、Decision adapter 和 Detector adapter；三个组件必须执行不同功能，IR/SAR 两个检测器不能替代任务决策模型。实现沿用已评审 Contract，不新增平行 Pipeline。正式装配必须提交 `configs/model_registry.yaml`、验证登记 SHA256，确认默认检测器与候选检测器使用兼容的输入/预处理约定，或者在 fallback 时为实际检测器重新构造请求。最终结果必须同时记录 `requested_detector_id`、`resolved_detector_id`、`fallback_used` 和 `fallback_reason`。

`W3-S3-01` 的当前 `decision_v1` 已交付已知 IR/SAR 模态到 `det_ir/det_sar` 的轻量 MLP 路由、ONNX 与 CPU 对齐；它不是检测收益策略，也不宣称 mAP 提升。`strategy_ablation_v1` 已经使用冻结 test 完成一次同权重比较，结果低于 `rule_decision_v1`，故保持规则策略为当前性能基准，明确不在 test 上调参。后续策略版本才使用 train/val 上固定候选策略的检测收益构建标签；规则策略只作为 fallback。不得使用 test 选择动作或生成监督。`W3-S4-01` 只在配置声明 host 后处理时执行 NMS，并以 PT/ONNX/OM 同输入结果和原图坐标恢复作为验收。`W3-S6-01` 复用 Pipeline 已有阶段计时，只增加 ORT backend、离线 benchmark 和正式装配所需的计时对接。

## 6. 第 4 周：第一阶段报告和接口冻结

目标：形成可答辩的第一版闭环、实验表、部署准备说明和下一阶段风险清单。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W4-S1-01` | 同学 1 | 集成报告和演示脚本 v1 | W3 全链路任务 | 总体方案草稿、用户手册、演示步骤、提交清单 | 新环境完成 CPU 运行；报告覆盖研究现状、架构、算法、部署和性能 | 依赖阻塞 |
| `W4-S2-01` | 同学 2 | 更新数据工程报告 v1 | W2-S2-02、W3-S2-01 | 更新 `docs/data_engineering_report.md`，汇总来源、审计、划分、增强和限制 | 任意样本可追溯到源、split 和处理版本；不新增重复报告 | 已完成 |
| `W4-S3-01` | 同学 3 | 场景与决策实验报告 v1 | W3-S3-02 | 分类指标、质量示例、策略消融 | 不把无标签气象条件当监督类别 | 技术证据已完成，最终汇编随比赛包 |
| `W4-S4-01` | 同学 4 | IR/SAR mAP 报告 v1 | W3-S4-01 | det_ir/det_sar 指标、配置和可视化 | raw 与候选处理使用同一 split | 技术证据已完成，最终汇编随比赛包 |
| `W4-S5-01` | 同学 5 | New-mAP50/KRR 报告 v1 | W3-S5-01 | 无旧数据 baseline/KD/LwF 对比和版本决策 | 每轮指标、更新时间、迭代/收敛和晋级原因完整 | 依赖阻塞 |
| `W4-S6-01` | 同学 6 | 部署准备报告 v1 | W3-S6-01 | ONNX 检查、CPU benchmark、ATC 模板 | CPU 数据和 310B 实测声明严格区分 | 已完成 |
| `W4-S6-02` | 同学 6 | 昇腾 310B 全模型实机部署与性能验收 | W4-S6-01、可用 CANN/ATC/ACL 环境和 310B 设备 | Scene/Decision/Detector/增量候选 OM、ATC 日志、ACL 推理、延迟/P95/FPS、设备摘要 | 所有正式模型真实上板；完整单帧链路统计 FPS；不得用 CPU 或模拟数据代替 | 候选技术验收已完成：基础四模型、`sensor_v1` 和六类别 IR/SAR 候选均在 Ascend310B4 通过 OM/ACL/Pipeline；基础顺序链路为 IR `14.94 FPS`、SAR `15.14 FPS`，匿名 AUTO 完整读图到写结果为 `9.76 FPS`（均为 10 warmup、30 measured）。候选晋级仍等待官方 New-mAP50/KRR |

### 当前冲分执行卡：R2 Round 1

目标是争取 New-mAP50/KRR 的 20 分，不以 R1/base/test 指标选择候选。每个模态最多比较 C0/KD-LwF 基线、C1/强蒸馏、C2/弱蒸馏三组；训练、validation 和排名只使用 `datasets_r2_inc_train` 的 `incremental_round_1`。候选必须通过新类输出饱和检查，统一由 `tools.select_incremental_candidate` 按新类 mAP50、旧类代理 mAP50、teacher drift、更新时延排序。详情与回传字段见 [R2 增量模型冲分 GPU 操作单](GPU_INCREMENTAL_SCORE_SPRINT.md)。

## 7. 第 4 周阶段验收

必须同时满足：

```text
[ ] data/split/classes 已冻结并可追溯
[ ] SceneResult、QualityResult、StrategyResult、DetectionResult 已串通
[ ] 场景、决策、检测至少三个不同功能模型真实执行
[ ] det_ir 和 det_sar 有独立指标或明确未完成原因
[ ] 无旧基础样本类别增量至少有一轮可复现实验
[ ] CPU backend 输出完整阶段耗时和端到端 FPS
[ ] 所有正式模型具备 ONNX 交付信息和 310B 部署计划
[ ] pytest 全量通过
[ ] 所有模块 README 与真实实现状态一致
[ ] develop 可由单一命令完成演示
```

阶段验收完成后，由同学 1 发起 `develop -> master` PR；未通过验收时继续在 `develop` 修复，不直接向 `master` 提交。
