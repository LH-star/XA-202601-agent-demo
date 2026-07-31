# Issue #34 比赛评分契约与三模型验收设计

## 背景与目标

Issue #34 要求在不替代同学 3、4、5 正式模型工作的前提下，由同学 1 对齐比赛评分语义、三种功能模型装配门禁和场景描述边界。本次实现以 `origin/develop@1147617` 为基线，只修改公共契约、集成层、相关测试及对应文档。

比赛确认口径如下：

- 增量检测正式评分使用 mAP50，mAP50-95 只作为诊断指标。
- `KRR = old_mAP50_after / old_mAP50_before`，因此 KRR 可以大于 1。
- `old_mAP50_before == 0` 时 KRR 不可定义，必须显式失败，不能产生 NaN 或 Infinity。
- 三种不同功能模型是场景理解、任务决策、目标检测；IR/SAR 两个 Detector 实例仍只代表目标检测这一种功能。
- IR 与 SAR 是独立模态，Contracts v1 继续使用单个 `ImageInput`，不增加配对或同步融合接口。
- 场景描述不能读取文件名、目录、标签 metadata；未提供监督标签的天气字段固定输出 `unknown`。

## 修改边界

允许修改：

- `common/` 中的公共 Contract、稳定导出和公共说明。
- `schemas/` 中与本 Issue 对应的 JSON Schema。
- `pipeline/` 中的集成装配门禁、派生场景描述函数和模块说明。
- `tests/` 中上述公共行为的单元及协作文档测试。
- `docs/module_contracts.md`、`docs/issue_backlog.md` 及必要的同学 1 集成文档。

明确不修改：

- `scene_understanding/`、`decision/`、`detection/`、`incremental/`、`data_pipeline/`、`deployment/` 的实现代码。
- 正式模型训练、权重、数据划分、模型精度或 Ascend 310B 部署代码。
- 任何 IR/SAR 强制融合接口。

## KRR 契约

在 `common/contracts_v1.py` 提供公共 `calculate_krr(old_map_before, old_map_after)`：

1. 两个输入必须是有限实数，且 mAP50 范围为 `[0, 1]`。
2. `old_map_before` 必须严格大于 0；为 0 时抛出 `ContractError`。
3. 返回 `old_map_after / old_map_before`，只限制结果大于等于 0，不设置上限。

`IncrementalEvaluationResult` 使用同一语义：

- `old_map_before` 改为 `(0, 1]`。
- `krr` 改为 `[0, +∞)` 且必须为有限值。
- `krr` 必须与公共计算函数的结果在浮点容差内一致，避免字段名保留但语义漂移。

JSON Schema 同步使用 `exclusiveMinimum: 0` 表达非零分母，并移除 `krr.maximum`。安全序列化继续使用现有 `common.serialization`，测试新增 KRR 大于 1 的往返覆盖以及零分母、NaN、Infinity 错误路径。

## 可审计场景描述契约

新增独立的 `SceneDescriptionResult`，不修改现有 `PipelineResult`，避免扩大兼容性影响。结果包含：

- `frame_id`、`trace_id`：请求身份。
- `scene_label`、`sensor_type`、`scene_confidence`：结构化场景来源。
- `quality_level`、`blur_score`、`contrast_score`、`noise_score`、`brightness_score`：沿用 `QualityResult` 字段名的结构化质量来源。
- `weather`：当前固定为 `unknown`。
- `description`：由上述结构化字段确定性生成的可读描述。
- `scene_model_version`、`quality_model_version`：来源模型审计字段。
- `warnings`、`contract_version`：统一告警和版本字段。

`pipeline/scene_description.py` 提供纯函数 `build_scene_description(scene, quality)`：

- 只接收 `SceneResult` 与 `QualityResult`，因此无法访问文件名、目录或标签 metadata。
- 要求二者的 `frame_id`、`trace_id` 完全一致，否则显式失败。
- 按首次出现顺序合并并去重 warnings。
- 始终把 `weather` 写成 `unknown`，不从其他指标猜测天气。
- 按固定字段顺序和数值格式生成 `description`，使相同输入得到相同结果。

新增对应 JSON Schema，并通过稳定公共导出暴露结果类型和生成函数。

## 三功能模型装配门禁

在 `pipeline/factory.py` 增加可单独测试的 `validate_functional_model_assembly(...)`，并由 `PipelineComponents.__post_init__` 调用：

- Scene 角色必须满足 `SceneAnalyzer`。
- Decision 角色必须满足 `DecisionEngine`。
- Detector 角色必须至少有一个满足 `Detector` 的注册实例。
- Scene、Decision、Detector 三个角色不能由同一个对象实例跨角色冒充。
- Detector 数量不参与功能模型数量计算；两个或更多 IR/SAR Detector 仍只覆盖 Detector 角色。

现有 `QualityEstimator`、`Preprocessor`、`IncrementalSelector` 仍是流水线必需组件，但不计入比赛要求的三种功能模型。

## 测试策略

按 TDD 顺序先写失败测试，再实现最小代码：

1. `tests/test_contracts_v1.py`：KRR 大于 1、公式一致性、零分母及非有限值。
2. `tests/test_json_schemas.py`：Schema 接受 KRR 大于 1、拒绝零分母，并验证场景描述 Schema。
3. `tests/test_serialization_v1.py`：KRR 与场景描述的标准 JSON 往返，无 NaN/Infinity。
4. 场景描述测试：身份不一致失败、天气固定 unknown、确定性文本、告警去重。
5. `tests/test_pipeline_factory.py`：缺失 Scene、Decision、Detector 均失败；两个 Detector 不能补足 Decision；跨角色复用同一实例失败。
6. `tests/test_collaboration_docs.py`：文档明确 mAP50、KRR、三功能角色、IR/SAR 非融合与 unknown 天气边界。

验收先运行 Issue 指定的定向测试（仓库实际序列化文件名为 `tests/test_serialization_v1.py`），再运行全量 `pytest -q`。

## 兼容性与交付

- 保留所有现有字段名和现有 Protocol 方法签名。
- 不给 `PipelineResult` 增加必填字段。
- 新增 Contract、Schema、生成函数和门禁均位于同学 1 的公共/集成区域。
- 提交前检查 `git diff --name-only origin/develop...HEAD`，确认没有越界修改。
- 分支使用 `codex/competition-contract-alignment`，提交信息引用并最终关闭 Issue #34。
