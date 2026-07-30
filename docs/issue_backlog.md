# XA-202601 第 1–4 周可领取任务清单

本文档把六人分工拆成可独立领取、可验收、可通过 PR 合入 `develop` 的任务。它是项目的**任务规划基线**，保存任务编号、依赖、边界和验收口径；[GitHub Issues](https://github.com/LH-star/XA-202601-agent-demo/issues) 保存实时状态、负责人、每日进度、阻塞和验收结果。每个任务对应一个短生命周期分支和一个 PR。字段、Protocol 和迁移规则只以 [模块契约](module_contracts.md) 为准，模型资源与装配方式只以 [正式模型接入指南](model_integration_guide.md) 为准；本清单引用接口，不另建一套 Contract。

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
| 同学 2：`W3-S2-01` | `W1-S2-01` 数据审计、`W2-S2-01` canonical split 与本地 bootstrap 已完成；第三阶段增强候选和 sensor views 规划保留但当前暂缓，恢复后仍不会重新划分数据 |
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

## 当前发布队列

当前共发布 1 个总览 Issue 和 9 个岗位 Issue。GitHub Issues 与 PR 保存实时状态，本表只记录稳定任务范围、依赖和排期决定，不记录 PR 复审进度。发布不等于依赖已经满足；暂缓不等于完成，依赖未满足的任务不得绕过上游自行改数据或接口。

| GitHub | 任务 | 负责人 | 当前目标 | 执行规则 | 推荐分支 |
| --- | --- | --- | --- | --- | --- |
| [#19](https://github.com/LH-star/XA-202601-agent-demo/issues/19) | 总览 | 同学 1 | 领取、汇报与验收入口 | 开放，持续维护 | `develop` 上只做审核，不在总览分支写模型 |
| [#13](https://github.com/LH-star/XA-202601-agent-demo/issues/13) | `W1-S3-01` | 同学 3 | 场景与质量接口 baseline | 实时状态与评审结论见 #13 | `feat/scene-quality-baseline` |
| [#14](https://github.com/LH-star/XA-202601-agent-demo/issues/14) | `W1-S5-01` | 同学 5 | 冻结 base/incremental 数据协议 | 实时状态与评审结论见 #14 | `feat/incremental-data-protocol` |
| [#15](https://github.com/LH-star/XA-202601-agent-demo/issues/15) | `W1-S6-01` | 同学 6 | ONNX 模型交付规范 | 实时状态与验收结论见 #15 | `feat/deployment-onnx-spec` |
| [#16](https://github.com/LH-star/XA-202601-agent-demo/issues/16) | `W3-S2-01` | 同学 2 | sensor views、IR/SAR 独立增强候选与 excluded 清单 | 暂缓，规划保留，本轮不实施 | `feat/data-independent-augmentation` |
| [#17](https://github.com/LH-star/XA-202601-agent-demo/issues/17) | `W2-S4-01` | 同学 4 | 训练 `det_ir` baseline | 依赖 #16，当前阻塞 | `feat/detection-ir-baseline` |
| [#18](https://github.com/LH-star/XA-202601-agent-demo/issues/18) | `W2-S4-02` | 同学 4 | 训练 `det_sar` baseline | 依赖 #16，当前阻塞 | `feat/detection-sar-baseline` |
| [#21](https://github.com/LH-star/XA-202601-agent-demo/issues/21) | `W2-S3-01` | 同学 3 | 四场景像素分类模型 | 暂缓，后续重开 | `feat/scene-classifier-v1` |
| [#22](https://github.com/LH-star/XA-202601-agent-demo/issues/22) | `W2-S5-01` | 同学 5 | Replay baseline | 暂缓，后续重开 | `feat/incremental-replay-v1` |
| [#23](https://github.com/LH-star/XA-202601-agent-demo/issues/23) | `W2-S6-01` | 同学 6 | ONNX 检查与 CPU 推理验证 | 暂缓，后续重开 | `feat/deployment-onnx-check` |

同学 1 当前负责 Issue 分配、Contract 答疑、PR 审核和公共基线维护；`W3-S1-01` 等同学 3、4 的正式模型入口完成后再发布。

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

### [#16 W3-S2-01：分模态增强、sensor views 与排除清单](https://github.com/LH-star/XA-202601-agent-demo/issues/16)

- **排期决定：**暂缓，规划保留，本轮不实现、不提交未完成工具；恢复时从最新 `develop` 重新建分支。
- **负责人：**同学 2；难度中；按当前新增对接工作预计 4–6 个工作日。
- **依赖：**`artifacts/yolo_dataset`、`base_split_v1`、train/val/test=540/104/106。
- **已有基础：**三档 denoise preset、IR/SAR 独立 mode、候选数据集生成、manifest/report 复制和标签保护。
- **新增上游工具：**`tools/build_sensor_yolo_views.py` 与 `tests/test_sensor_yolo_views.py`。
- **固定视图：**`artifacts/yolo_dataset/views/ir/dataset.yaml`，IR：380 / 77 / 83；`artifacts/yolo_dataset/views/sar/dataset.yaml`，SAR：160 / 27 / 23；另一传感器数量必须为 0。
- **必须交付：**两个只含路径列表的 sensor views；denoise light/medium/strong；IR raw+SAR denoise；label SHA256 不变；image-label stem 对应；`augmentation_report.md`；`docs/excluded_samples.csv`。
- **边界：**不复制或重分原图；不覆盖 raw；不假设 IR/SAR 配准；CLAHE/sharpen 不作为主方向。
- **验收：**`python -m pytest -q tests/test_sensor_yolo_views.py tests/test_data_engineering_manifests.py tests/test_dataset_split.py tests/test_data_bootstrap.py`，再运行全量 pytest。
- **拒绝条件：**手工建立子集；改变 label/split；只交增强截图；sensor 数量不一致；提交生成数据到 Git。

### [#17 W2-S4-01：训练并交付 IR 检测基线 det_ir](https://github.com/LH-star/XA-202601-agent-demo/issues/17)

- **启动条件：**依赖 #16 的 IR view；视图未验收前不得正式训练。
- **负责人：**同学 4；难度高；数据入口就绪后预计 3–4 个工作日。
- **依赖：**#16 的 `artifacts/yolo_dataset/views/ir/dataset.yaml`；缺失时标记 `blocked by #16`，不得自行重分。
- **固定数据：**IR train/val/test=380/77/83，三个 split 中 SAR=0，raw 为主基准。
- **已有基础：**`detection/yolo_backend.py`、`detection/postprocess.py`、`pipeline/factory.py` 和 registry loader。
- **代码落点：**`detection/configs/det_ir_v1.yaml`、训练/评估入口或完整 CLI 配置、正式 adapter 测试、`docs/metrics/det_ir_v1.json`、README。
- **必须交付：**配置与完整命令；固定 IR test=83 的 Precision/Recall/mAP50/mAP50-95；权重共享位置、model/version、SHA256；runtime `detector_id=det_ir`；原图 `xyxy_pixels`；Pipeline 注入；PT→ONNX 交付信息。
- **验收：**`python -m pytest -q tests/test_yolo_backend.py tests/test_detection_model.py tests/test_pipeline_factory.py tests/test_pipeline_v1.py`，再运行全量 pytest 和固定 IR test 评估。
- **拒绝条件：**全部 750 张混合集指标；官方 `yolov8n.pt` 或猫图；只有截图/1 epoch smoke；无权重 SHA256；根目录临时脚本；resize 坐标未恢复。

### [#18 W2-S4-02：训练并交付 SAR 检测基线 det_sar](https://github.com/LH-star/XA-202601-agent-demo/issues/18)

- **启动条件：**依赖 #16 的 SAR view；视图未验收前不得正式训练。
- **负责人：**同学 4；难度高；数据入口就绪后预计 3–4 个工作日。
- **依赖：**#16 的 `artifacts/yolo_dataset/views/sar/dataset.yaml`；缺失时标记 `blocked by #16`。
- **固定数据：**SAR train/val/test=160/27/23，三个 split 中 IR=0，先完成 raw 主基准。
- **代码落点：**`detection/configs/det_sar_v1.yaml`、训练/评估入口或完整 CLI 配置、正式 adapter 测试、`docs/metrics/det_sar_v1.json`、README。
- **必须交付：**固定 SAR test=23 指标；权重共享位置、model/version、SHA256；runtime `detector_id=det_sar`；原图坐标；Pipeline 注入；PT→ONNX 交付信息。
- **候选对比：**SAR denoise 只能在 raw 完成后比较，并保持 split、初始化、epochs、imgsz 和评估口径一致。
- **验收：**与 #17 相同的代码边界测试，再运行全量 pytest 和固定 SAR test 评估。
- **拒绝条件：**750 张混合集指标；只有截图；用官方权重冒充；无 raw 基准；denoise 对比口径不同；绕过 Router/adapter。

### [#21 W2-S3-01：训练并交付四场景图像分类 baseline](https://github.com/LH-star/XA-202601-agent-demo/issues/21)

- **排期决定：**暂缓，GitHub Issue 后续进入该阶段时重新开启；暂缓不等于完成。
- **负责人：**同学 3；难度高；预计 4–7 个工作日。
- **依赖：**#13、`docs/scene_manifest.csv`、`base_split_v1`。
- **已有基础：**`MultiModalManifestDataset(mode="classification", transform=...)`、reference scene baseline 和 `PipelineComponents`。
- **代码落点：**`scene_understanding/model.py`、`train.py`、`evaluate.py`、`adapter.py`、`configs/scene_v1.yaml`、`tests/test_scene_model.py`、`docs/metrics/scene_v1.json`。
- **必须交付：**固定 test=106 的 Accuracy、Macro-F1、混淆矩阵、sensor×scene 指标；权重/version/SHA256；像素 SceneAnalyzer；Pipeline 注入；防 metadata/文件名泄漏测试。
- **预处理：**Dataset 默认返回 RGB PIL image，正式训练必须通过可选 `transform` 明确 ToTensor、归一化和 resize。
- **部署对接：**提供 ONNX 导出信息供 #23 使用，但在没有 ONNX 样例时不把部署实测作为场景模型训练本身的完成证明。
- **验收：**运行训练和固定 test CLI；`python -m pytest -q tests/test_scene_model.py tests/test_pipeline_factory.py`；再运行全量 pytest。
- **拒绝条件：**从文件名、目录或 metadata 推断 scene；test 参与训练/调参；只交 notebook/截图；创造新场景标签。

### [#22 W2-S5-01：实现并评估 Replay 增量学习 baseline](https://github.com/LH-star/XA-202601-agent-demo/issues/22)

- **排期决定：**暂缓，GitHub Issue 后续进入该阶段时重新开启；暂缓不等于完成。
- **负责人：**同学 5；难度高；依赖满足后预计 5–7 个工作日。
- **依赖：**#14，以及 #17/#18 至少一个可复现 base detector；未满足时只完成 loader/config/test 并标记 blocked。
- **已有基础：**在线 `IncrementalSelector` reference 和 `IncrementalEvaluationResult`；在线 Pipeline 不调用训练器。
- **代码落点：**`incremental/replay.py`、`train_replay.py`、`evaluate.py`、`evaluator.py`、`configs/replay_v1.yaml` 和专项测试。
- **必须交付：**固定 seed/stage/版本；每轮样本追踪；old mAP before/after、KRR、New-mAP、更新时间；结构化晋级或拒绝；候选权重 SHA256。
- **验收：**运行 replay 训练和固定版本评估；`python -m pytest -q tests/test_incremental_manifest.py tests/test_incremental_replay.py tests/test_incremental_evaluator.py tests/test_pipeline_v1.py`；再运行全量 pytest。
- **拒绝条件：**无正式 base detector；test 泄漏；只有最终 mAP；使用 `bool consider()` 替代结构化结果；逐帧在线训练。

### [#23 W2-S6-01：实现 ONNX 检查与 CPU 推理验证工具](https://github.com/LH-star/XA-202601-agent-demo/issues/23)

- **排期决定：**暂缓，GitHub Issue 后续进入该阶段时重新开启；暂缓不等于完成。
- **负责人：**同学 6；难度中；ONNX 样例就绪后预计 2–3 个工作日。
- **依赖：**#15，以及同学 3/4 至少一个正式 ONNX；无正式模型时只能使用明确标记的 toy model 开发。
- **代码落点：**`deployment/check_onnx.py`、必要的 ORT backend/reporting 和 `tests/test_deployment_backend.py`、`tests/test_deployment_benchmark.py`。
- **必须交付：**文件/SHA256/opset/schema/dynamic axis 检查；ORT CPU warmup/measured；PT/ONNX 同输入比较或不可比较原因；标准 JSON/Markdown 报告；失败退出码；ATC 参数模板。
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

**输入输出限制：**`SceneResult.scene_label` 只能是 `air / sea / urban / forest / unknown`，`sensor_type` 只能是 `IR / SAR / unknown`；晴天、雾天、雨天、遮挡和干扰不能伪装成监督标签。质量分数必须是 `[0, 1]` 内有限值。`StrategyResult.detector_id` 只是请求值，Decision 不解析 Router，也不运行检测器；所有在线结果必须保持同一 `frame_id` 和 `trace_id`。

**资源与报告：**权重放在 `artifacts/models/scene/<model_id>/`，Git 提交训练配置、类别来源、数据版本、混淆矩阵、Macro-F1、按 `sensor×scene` 的指标和复现命令。正式模型登记到 `configs/model_registry.yaml`，不得登记个人电脑绝对路径。

**当前任务与依赖：**先运行 `tools.bootstrap_local_data` 初始化 `base_split_v1`，完成并验收 `W1-S3-01`。`W2-S3-01` 当前暂缓；后续重开并完成场景分类 baseline 后，才进入 `W3-S3-01` Decision Model 和 `W3-S3-02` 策略消融。消融依赖同学 4 的固定检测权重和相同 test split。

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

**当前任务与依赖：**先等待 #16 生成统一 sensor views：IR 使用 `artifacts/yolo_dataset/views/ir/dataset.yaml`，数量为 380/77/83 且 SAR=0；SAR 使用 `artifacts/yolo_dataset/views/sar/dataset.yaml`，数量为 160/27/23 且 IR=0。视图缺失时标记 `blocked by #16`，不得自行筛选、复制或重新随机划分。随后完成 `W2-S4-01`、`W2-S4-02` 的独立 IR/SAR baseline，再完成 `W3-S4-01` 坐标恢复、NMS 和可视化。所有对比使用同一 canonical split；raw 为主基准，denoise 只作为候选，不默认替换 raw。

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

**代码边界：**在线选样、离线训练、Replay/KD/EWC 和评估代码写入 `incremental/`，测试写入 `tests/test_incremental_selector.py`、`tests/test_incremental_evaluator.py`。不得修改基础检测训练、原始数据、Pipeline 调用顺序或部署 backend。

**必须实现的接口：**

```python
IncrementalSelector.select(item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult
IncrementalEvaluator.evaluate(base_model_version: str, candidate_model_version: str, stage: str) -> IncrementalEvaluationResult
```

**输入输出限制：**在线 Selector 只判断样本是否进入候选池，返回 `selected`、稳定 reason code 和 `[0, 1]` 不确定度；不得在逐帧 Pipeline 中训练。离线 Evaluator 返回 old mAP before/after、KRR、New-mAP、更新时间、晋级结论和拒绝原因；不得退化成 `consider() -> bool`，也不得放入 `PipelineResult`。

**资源与报告：**候选模型放在 `artifacts/models/incremental/<model_id>/`，候选样本和 replay buffer 放在被 Git 忽略的 artifacts 目录。Git 提交阶段配置、随机种子、base/candidate 版本、每轮样本清单摘要、New-mAP/KRR、更新时间、晋级门槛和 Replay/KD 消融报告。

**当前任务与依赖：**先完成并验收 `W1-S5-01` 数据阶段协议。`W2-S5-01` 当前暂缓；后续重开且同学 4 基础检测器可复现后，再完成 Replay baseline 和 `W3-S5-01` Replay + KD。不得随意创建新类别；阶段先使用已有 `base_train/base_val/base_test` 结构。

**验收命令：**

```powershell
python -m pytest -q tests/test_incremental_selector.py tests/test_incremental_evaluator.py tests/test_pipeline_v1.py
python -m pytest -q
```

验收必须覆盖选中/不选中、稳定 reason、候选可追溯、晋级/拒绝、指标有限值、版本身份和“在线 Pipeline 不调用 Evaluator”。

**PR 必交：**Selector/Evaluator 实现、测试、阶段配置、指标与消融摘要、模型版本记录、复现命令和 README 状态更新；候选权重、缓存图像和 replay 原始内容不提交 Git。

**同学 1 集成：**只交付在线 Selector 的导入路径、构造参数和版本，供 `PipelineComponents.incremental_selector` 注入；Evaluator 的命令、输入版本和结构化结果交给同学 1 做离线晋级审查，不接入逐帧 Pipeline。

**reference 边界：**当前 metadata buffer 只验证在线结构化选样，不代表 Replay、KD、EWC、New-mAP 或 KRR 已完成。正式 Selector 接入后可停止默认使用该 buffer；若仍作为消融基线则保留，Evaluator 完成不自动意味着在线 reference 必须删除。

### 同学 6：部署与工程化交付卡

**代码边界：**ONNX/OM 转换、模型检查、CANN/ATC/ACL、板端程序和 benchmark 写入 `deployment/`，测试写入 `tests/test_deployment_backend.py`、`tests/test_deployment_benchmark.py`。不得修改训练算法、场景/检测策略、数据标签或 split。

**必须实现的接口：**Contracts v1 当前不冻结统一部署 backend Protocol。部署适配器必须在对应 `SceneAnalyzer` 或 `Detector` 内把 ONNX/OM 私有输出转换为公共结果；离线设备评估返回 `DeploymentBenchmarkResult`，不得把 ACL 缓冲区传给 Pipeline。若确需新增 Protocol，必须先提交独立契约 PR，由同学 1 和直接上下游评审。

**输入输出限制：**逐帧结果继续使用原模块 Contract，阶段耗时由 Pipeline 汇总为 `DeploymentTimingResult`。离线 benchmark 必须记录 backend、模型版本、warmup 次数、measured 次数、平均/P95 延迟和端到端 FPS；所有数值必须有限。CPU、ONNX Runtime 和昇腾 310B 数据必须分开标注，未上板不得声称 310B 实测。

**资源与报告：**ONNX/OM 和设备侧资源放在 `artifacts/models/deployment/<model_id>/` 或对应模型目录，Git 提交导出配置、输入输出 schema、opset、ATC 命令模板、环境版本、SHA256、benchmark JSON/CSV 和设备测试说明。

**当前任务与依赖：**先正式验收 `W1-S6-01` 导出规范。`W2-S6-01` 当前暂缓；后续重开且获得同学 4 的 ONNX 样例后，再完成检查脚本、`W3-S6-01` CPU backend 与计时，最后在可用硬件上补 OM、ACL 和 310B 实测。

**责任分界：**PT→ONNX 由模型负责人完成；同学 6 验证 ONNX 是否符合交付规范，并负责 ONNX→OM 与 ACL/310B。没有正式 ONNX 时可以使用明确标记的 toy model 开发检查工具，但不得把 toy model 结果登记成正式模型结果。

**验收命令：**

```powershell
python -m pytest -q tests/test_deployment_backend.py tests/test_deployment_benchmark.py tests/test_pipeline_v1.py
python -m pytest -q
```

验收必须覆盖模型可加载、输入输出 schema、私有输出适配、warmup/测量口径、有限耗时、空结果和 backend 失败；有硬件时附实际 ATC/ACL 命令及设备日志摘要。

**PR 必交：**导出/检查/benchmark 代码、测试、环境与转换配置、benchmark 结果、模型资源摘要、复现命令和 README 状态更新；ONNX/OM 大文件、设备缓存和日志全集不提交 Git。

**同学 1 集成：**交付 backend 适配器导入路径、构造参数、模型版本、设备/运行时依赖、CPU fallback 和最小实例化示例。同学 1 负责把适配器装配到正式入口并核对 Pipeline 阶段耗时，不把设备细节写入控制器。

**reference 边界：**当前仓库没有可宣称为正式部署成果的 backend。CPU/mock 只能用于 CI 与接口联调；只有真实后端通过一致性测试、资源登记、设备实测和 Pipeline 装配后，才能更新为正式状态。

## 3. 第 1 周：冻结接口、数据清单和最小 baseline

目标：所有岗位知道输入输出，数据清单冻结，CPU MVP 链路可运行。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W1-S1-01` | 同学 1 | Contracts v1 已完成：冻结公共契约和错误语义 | 无 | `docs/module_contracts.md`、契约变更流程 | `python -m pytest -q tests/test_contracts_v1.py tests/test_errors.py` | 已完成 |
| `W1-S2-01` | 同学 2 | 生成原始数据审计清单 | 原始数据、classes.txt | `artifacts/data_manifest.csv`、`docs/label_check_report.md` | 750 图、750 标签、2957 框、无 fatal issue | 已完成 |
| `W1-S3-01` | 同学 3 | 场景与质量接口 baseline | 场景 manifest、公共契约 | Scene/Quality Mock 与 baseline 调用 | 单图返回合法 SceneResult 和 QualityResult | 进行中 |
| `W1-S4-01` | 同学 4 | YOLO 最小训练和推理链路 | raw dataset.yaml | smoke 权重、配置、`DetectionResult` 示例 | 一轮训练完成，权重可被 `YoloDetector` 加载 | 已完成 |
| `W1-S5-01` | 同学 5 | 冻结 base/incremental 数据协议 | incremental manifest | stage、版本和指标字段定义 | base_train/base_val/base_test 均可读取 | 进行中 |
| `W1-S6-01` | 同学 6 | 完成 ONNX 模型交付规范 | 最新 Contracts 和模型接入指南 | `deployment/export_onnx_spec.md` | 写明输入名、shape、dtype、opset、预处理、后处理和责任边界 | 实时状态见 GitHub #15 |

推荐分支：

```text
docs/contracts-v1
feat/data-audit
feat/scene-quality-baseline
feat/detection-smoke
docs/incremental-protocol
docs/onnx-export-spec
```

## 4. 第 2 周：冻结 split，形成三个真实模型入口

目标：数据 split 不再随意变化；Scene、IR Detector、SAR Detector 和 Replay baseline 都有可运行入口。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W2-S1-01` | 同学 1 | CPU V1 reference Pipeline 已完成 | W1-S1-01、各模块 reference | Pipeline Controller、trace_id、结构化结果 | 单图输出标准 V1 JSON，reference 不代表正式模型指标 | 已完成 |
| `W2-S2-01` | 同学 2 | 冻结防泄漏 canonical split 和本地 bootstrap | W1-S2-01 | `base_split_v1`、相对路径 manifest、dataset.yaml、SHA256 | 任意成员本地生成 train/val/test=540/104/106，group 无交叉 | 已完成 |
| `W2-S3-01` | 同学 3 | 训练四类场景分类 baseline | W1-S3-01、W2-S2-01 | 模型、config、混淆矩阵、Macro-F1 | 独立 test split 评估，按 sensor×scene 报告 | 暂缓，后续重开 |
| `W2-S4-01` | 同学 4 | 训练 `det_ir` baseline | W2-S2-01、#16 IR view | det_ir 权重、config、IR mAP 表 | IR test=83 指标和复现命令完整 | 依赖阻塞 |
| `W2-S4-02` | 同学 4 | 训练 `det_sar` baseline | W2-S2-01、#16 SAR view | det_sar 权重、config、SAR mAP 表 | SAR test=23 指标和复现命令完整 | 依赖阻塞 |
| `W2-S5-01` | 同学 5 | Replay baseline | W1-S5-01、基础检测器 | replay_buffer、训练入口、版本记录 | 输出 old mAP before/after、KRR、New-mAP | 暂缓，后续重开 |
| `W2-S6-01` | 同学 6 | ONNX 检查脚本 | W1-S6-01、检测 ONNX 样例 | `deployment/check_onnx.py` | ONNX 可加载并打印输入输出 schema | 暂缓，后续重开 |

## 5. 第 3 周：决策、独立增强、增量蒸馏和部署 backend

目标：把“场景认知→任务决策→检测器路由”变成独立模型链路，补齐端到端 backend。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W3-S1-01` | 同学 1 | 集成 Scene/Quality/Strategy/Detection | W2-S1-01、W2-S3-01、W2-S4-01/02 | Pipeline v2、fallback、阶段日志 | 契约测试与端到端测试通过 | 依赖阻塞 |
| `W3-S2-01` | 同学 2 | IR/SAR sensor views、独立增强候选与 excluded 清单 | W2-S2-01 | sensor-only YAML、增强报告、`excluded_samples.csv` | 视图计数固定、标签 hash 不变、参数可追溯 | 暂缓，未实现 |
| `W3-S3-01` | 同学 3 | Decision Model v1 | W2-S3-01、检测接口 | StrategyResult、策略配置、fallback | IR/SAR 正确路由，阈值范围合法 | 依赖阻塞 |
| `W3-S3-02` | 同学 3 | 固定策略 vs 决策策略消融 | W3-S3-01、W2-S4-01/02 | `docs/strategy_ablation.csv` | 同一 test split、同检测权重完成对比 | 依赖阻塞 |
| `W3-S4-01` | 同学 4 | 统一后处理与可视化 | W2-S4-01/02 | NMS、坐标恢复、可视化样例 | 输出原图 `xyxy_pixels`，类别顺序正确 | 依赖阻塞 |
| `W3-S5-01` | 同学 5 | Replay + KD | W2-S5-01 | distillation、候选版本和消融表 | 与 Replay-only 使用同一增量轮次比较 | 依赖阻塞 |
| `W3-S6-01` | 同学 6 | CPU backend 与全链路 Timer | W2-S6-01、W3-S1-01 | CPU backend、timer、benchmark | 分阶段耗时之和与总耗时口径一致 | 依赖阻塞 |

## 6. 第 4 周：第一阶段报告和接口冻结

目标：形成可答辩的第一版闭环、实验表、部署准备说明和下一阶段风险清单。

| Issue | 负责人 | 任务 | 依赖 | 交付物 | 验收 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `W4-S1-01` | 同学 1 | 集成报告和演示脚本 v1 | W3 全链路任务 | `docs/integration_report.md`、演示步骤 | 新环境按文档完成一次 CPU 运行 | 依赖阻塞 |
| `W4-S2-01` | 同学 2 | 数据资源说明 v1 | W3-S2-01 | 数据来源、审计、划分、增强和限制 | 任意样本可追溯到源、split 和处理版本 | 依赖阻塞 |
| `W4-S3-01` | 同学 3 | 场景与决策实验报告 v1 | W3-S3-02 | 分类指标、质量示例、策略消融 | 不把无标签气象条件当监督类别 | 依赖阻塞 |
| `W4-S4-01` | 同学 4 | IR/SAR mAP 报告 v1 | W3-S4-01 | det_ir/det_sar 指标、配置和可视化 | raw 与候选处理使用同一 split | 依赖阻塞 |
| `W4-S5-01` | 同学 5 | New-mAP/KRR 报告 v1 | W3-S5-01 | Replay/KD 对比和版本决策 | 每轮指标和晋级原因完整 | 依赖阻塞 |
| `W4-S6-01` | 同学 6 | 部署准备报告 v1 | W3-S6-01 | ONNX 检查、CPU benchmark、ATC 模板 | CPU 数据和 310B 实测声明严格区分 | 依赖阻塞 |
| `W4-S6-02` | 同学 6 | 昇腾 310B 实机部署与性能验收 | W4-S6-01、可用 CANN/ATC/ACL 环境和 310B 设备 | OM、ATC 日志、ACL 推理、延迟/P95/FPS、设备环境摘要 | 真实设备完成推理；不得用 CPU 或模拟数据代替 | 硬件阻塞 |

## 7. 第 4 周阶段验收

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
