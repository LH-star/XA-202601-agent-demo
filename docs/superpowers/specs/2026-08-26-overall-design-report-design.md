# XA-202601 总体方案设计报告设计说明

## 1. 目标与读者

基于官方《附件2-总体方案设计报告模板》生成可继续补充身份信息、可用于比赛技术审阅的中文 Word 成稿。主要读者为赛事评审专家、项目负责人和部署验收人员。报告重点回答系统为何这样设计、数据与模型如何流转、哪些结论已有证据、哪些环节仍受外部条件阻塞。

## 2. 输出与版式

- 输出：`docs/XA-202601总体方案设计报告.docx`。
- 沿用模板的 A4 封面、摘要、目录、六章正文和“附件1：团队介绍”结构。
- 封面项目编号填写 `XA-202601`，学校、团队成员、指导老师及校徽统一使用 `【待填写】`。
- 正文预计 25–35 页，使用模板既有中文字体、页边距、页码和标题层级。
- 目录使用 Word TOC 字段；图表提供编号、标题和正文引用。

## 3. 章节设计

1. **研究背景**：时变场景下 IR/SAR 场景认知、目标检测、类别增量和端侧部署的任务价值与挑战。
2. **国内外研究现状**：从红外/合成孔径雷达感知、YOLO 检测、轻量场景分类、知识蒸馏与无旧样本类别增量、ONNX/昇腾部署五条线概述，并仅引用论文或官方技术资料。
3. **算法设计方案**：总体架构、Contracts v1、离线数据工程、场景模型、质量估计、决策与路由、IR/SAR 独立检测、增量学习、在线 Pipeline、可审计与 fallback。
4. **算法部署方案**：PT→ONNX→OM/ACL 路线、模型 registry 与 SHA256、CPU ONNX Runtime 验证、310B 预检边界和最终端侧验收方法。
5. **验证与实验**：数据审计与固定划分、增强对比、场景分类、IR/SAR 检测、决策消融、正式 ONNX Pipeline smoke、增量候选饱和门禁、测试与 readiness。
6. **总结与展望**：总结已完成的仓库内成果，并把官方增量评估、真实 310B 验证和最终比赛包列为仅有的三项外部待办。
7. **附件1：团队介绍**：保留六人岗位结构和身份占位符，不虚构学校、姓名、导师或实验室信息。

## 4. 事实来源与指标口径

仓库内以下文件是技术事实源：

- 数据：`docs/data_engineering_report.md`、`docs/base_split_manifest.csv`、`docs/data-revisions.md`。
- 场景：`docs/metrics/scene_v1.json`。
- 检测：`docs/metrics/det_ir_v1.json`、`docs/metrics/det_sar_v1.json`。
- 决策：`docs/metrics/strategy_ablation_v1.json`、`docs/metrics/decision_v2_gpu_handoff.json`。
- 增量：`docs/metrics/incremental_round_1_gpu_handoff.json`。
- 部署与集成：`docs/metrics/deployment_preflight_v1.json`、`docs/metrics/pipeline_onnx_v1_smoke.json`、`configs/model_registry.yaml`。
- 总体状态：`docs/metrics/project_readiness_v1.json`。

检测主指标统一写为 mAP50，mAP50-95 只作为辅助诊断；场景识别使用 Accuracy 和 Macro-F1。CPU ONNX Runtime 结果不得表述为 Ascend 310B 实测。训练数据上的增量饱和扫描不得表述为官方 New-mAP50 或 KRR。

## 5. 图表设计

- 图 1：系统总体架构，区分离线数据/训练链和在线推理链。
- 图 2：单帧在线 Pipeline，明确 `ImageInput → Scene/Quality → Decision → Router → Detector → IncrementalSelector → PipelineResult`。
- 图 3：数据工程流转与 canonical split。
- 图 4：PT→ONNX→OM/ACL 部署路线及当前完成边界。
- 表：基础数据统计、传感器划分、增强对比、场景指标、IR/SAR 检测指标、策略消融、部署状态、readiness 门禁和外部阻塞。

图形采用简洁中文框图，不增加未经实现的功能。状态颜色只用于区分“已验证”“reference/fallback”“外部待验证”，并在图例中说明。

## 6. 质量与验收

- 从模板副本生成，不修改原模板。
- 清除所有模板示例文字、`XXXXXX` 和无说明的空白字段；身份字段使用明确占位符。
- DOCX 可正常打开，标题层级、目录、图表、分页、页码和中英文字符无乱码。
- 使用 Microsoft Word 导出 PDF，再把每页渲染为 PNG，逐页检查裁切、重叠、表格断裂、孤行和空白页。
- 最终只交付 DOCX；PDF/PNG 仅作为本地 QA 中间产物放在 `artifacts/`。

## 7. 明确不做

- 不修改原始数据、模型权重、registry 或 Pipeline 代码。
- 不填写未知团队身份。
- 不虚构晴天、雨天、雾天、遮挡、干扰等监督标签。
- 不宣称已完成官方增量测试、OM 生成、ACL 推理或 310B FPS/P95。
- 不把 IR/SAR 描述为空间配准的双模态同步输入。
