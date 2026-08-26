# XA-202601 项目收口 v1 设计

## 目标

在不虚构外部结果、不重新扩大算法范围的前提下，完成当前条件下所有可验证收尾，使仓库能够明确回答：哪些能力已经完成、哪些只等待外部资源、当前机器是否具备运行正式链路的本地资源。

## 范围边界

本轮仅保留三个未完成项：

1. 等待官方增量测试集后计算正式 `New-mAP50`、旧类保持率与 `KRR`；
2. 等待真实昇腾 310B、CANN、ATC、ACL 环境后完成 OM 转换和板端性能验收；
3. 在前两项证据齐备后生成最终比赛提交包、最终报告和演示视频。

除此之外，不把“待 PR 同步”“本地完成”“reference/proxy 命名不清”等状态继续留作未完成任务。模型优化不是本轮范围：Decision v2 已按固定 val 验证且未超过规则策略，正确结论是保留规则策略，而不是为了完成度继续在 test 上调参。

## 现有实现的正式归类

- `pipeline.scene_description.build_scene_description` 已依据 `SceneResult` 与 `QualityResult` 生成 canonical 描述，天气固定为 `unknown`，不读取文件名或虚构天气监督；本轮将其归类为已完成并补齐调用说明，不修改 `PipelineResult` v1。
- `decision.quality_baseline.BasicQualityEstimator` 是无监督、确定性的质量特征提取器。在没有质量监督标签的前提下，它作为正式可解释组件保留，不冒充学习模型。
- `incremental.buffer.IncrementalBuffer` 是在线 metadata-only 候选选择器，禁止把 val/test 写入训练候选池。它作为正式在线选择实现保留，但不代表离线 KD/LwF 或官方增量指标。
- `build_v1_demo_pipeline()` 继续作为无权重 reference/CI 入口；`build_formal_pipeline()` 继续作为本地正式 PT、hybrid ONNX 和全 ONNX CPU 入口。二者职责不同，不互相删除。

## Readiness 检查器

新增 `tools/check_project_readiness.py`，只读取仓库内可追踪配置和证据，不训练模型、不修改 registry、不访问原始数据。

输出为标准 JSON，包含：

- `schema_version`；
- `status`：内部门禁全部通过时为 `ready_except_external_blockers`，否则为 `internal_gates_failed`；
- `internal_gates`：Contracts、数据工程、场景模型、检测模型、决策结论、正式 CPU/ONNX Pipeline、部署预检、增量重训实现门禁；
- `external_blockers`：固定为官方增量评估、310B 实机验收和最终比赛包；
- `local_prerequisites`：受限数据和模型权重是否存在，只描述当前机器状态，不改变项目完成结论；
- `summary`：通过、失败和外部阻塞计数。

内部证据缺失、JSON 非法、状态与约定不符时退出码为 `2`；内部门禁通过但仍有三个预期外部阻塞时退出码为 `0`。可用 `--output artifacts/project_readiness.json` 保存本机报告。

## 文档与状态收口

只更新已有入口，不新增平行 README：

- 根 `README.md`：增加 readiness 命令和“仅剩三项”的准确说明；
- `docs/issue_backlog.md`：把已落地任务改为完成或“实现完成，等待外部验收”，不再保留过期的“开放/待 PR”；
- 各模块 `README.md`：统一 SceneDescription、QualityEstimator、IncrementalSelector 与 reference/formal 边界；
- `docs/data_engineering_report.md`：补充 canonical sensor views、R2 审计与数据工程最终状态；
- `docs/metrics/project_readiness_v1.json`：提交一次不依赖本机私有权重的仓库级 readiness 快照。

模型权重、原始数据、GPU 交接 ZIP、`artifacts/` 和设备日志继续不进入 Git。

## GitHub 清理

逐一审阅 PR #25、#27、#40 是否还包含 `develop` 未拥有的有效实现。若功能已由当前正式实现和指标证据覆盖，则以说明评论关闭，不合并旧代码。Issue #17、#18 在确认对应 IR/SAR 权重、指标、ONNX 和正式 Pipeline 证据已进入 `develop` 后关闭。Issue #19 作为总览入口保留开放。

## 测试策略

1. 先为 readiness JSON、退出码、缺失证据和本地资源状态编写失败测试；
2. 实现最小检查器使测试通过；
3. 增加文档一致性测试，禁止重新出现“待 PR”“开放，优先实施”等过期状态；
4. 运行 readiness CLI、专项测试和全量 pytest；
5. `git diff --check`、暂存文件审计和 PR 文件范围审计全部通过后才提交。

## 验收标准

- readiness 命令在当前仓库输出所有内部门禁通过，并且只列出三个批准的外部阻塞项；
- 缺失或篡改任一关键证据时命令失败，不静默降级；
- 场景描述不包含晴天、雨天、雾天等无监督标签；
- 文档、backlog、模块 README 与实际代码/指标一致；
- 全量测试通过；
- Git 改动不包含权重、原始数据、ZIP、`artifacts/` 或设备结果；
- 过期 PR/Issue 有可追踪的关闭说明，不删除历史。
