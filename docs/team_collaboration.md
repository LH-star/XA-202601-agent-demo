# XA-202601 团队开发协作说明

本文档规定 XA-202601 六人项目组的分支策略、代码所有权、接口变更、Pull Request 和验收流程。所有成员在开始开发前必须阅读本文档和 [模块契约](module_contracts.md)。

## 1. 协作目标

项目第一阶段优先完成可运行闭环：

```text
IR/SAR 数据
  -> 数据审计与划分
  -> 场景认知与质量评估
  -> 任务决策
  -> IR/SAR 检测
  -> 增量学习
  -> CPU/ONNX/Ascend 后端
  -> 结构化结果与端到端耗时
```

接口先稳定，模块内部实现可逐步从 Mock 或 baseline 替换为真实模型。不得为了局部算法进度破坏公共契约和端到端链路。

## 2. 分支策略

只保留两个长期分支：

| 分支 | 用途 | 直接推送 |
| --- | --- | --- |
| `master` | 阶段验收通过的稳定版本 | 禁止 |
| `develop` | 团队集成、联调和下一版本基线 | 禁止 |

成员从 `develop` 创建短生命周期任务分支：

```text
feat/data-audit-mode-stats
feat/scene-mobilenet-baseline
feat/decision-strategy-v1
feat/detection-sar-baseline
feat/incremental-replay
feat/deploy-onnx-check
fix/pipeline-contract-mismatch
docs/module-readme
```

一个任务分支只解决一个 Issue。PR 合并后删除该分支，不为六名成员预建长期个人分支。

### 2.1 新任务标准流程

```powershell
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feat/<module>-<short-task>
```

开发完成后：

```powershell
python -m pytest -q
git status --short
git add <本模块文件> <关联测试> <必要文档>
git commit -m "feat(<module>): <简短说明>"
git push -u origin feat/<module>-<short-task>
```

随后创建 `feat/... -> develop` PR。禁止把 PR 目标选为 `master`。

### 2.2 发布流程

只有同学 1 或指定集成人员可以发起 `develop -> master` PR。发布 PR 必须满足：

- 全量测试通过；
- 端到端 CPU pipeline 可运行；
- 公共契约与各模块 README 一致；
- 数据 split 和 classes 没有未经审查的变化；
- 模型、配置、指标和数据版本可追溯；
- 不包含原始数据、权重、缓存或本机绝对路径产物。

## 3. 六人代码所有权

| 负责人 | 主要目录 | 负责内容 | 不直接负责 |
| --- | --- | --- | --- |
| 同学 1 系统架构与集成 | `common/`、`pipeline/`、根配置、集成测试 | 公共结构、Pipeline、配置、日志、随机种子、模型注册、全链路计时与集成 | 场景/检测/增量模型算法、数据清洗、设备后端内部实现 |
| 同学 2 数据工程 | `data_pipeline/`、数据类 `tools/`、数据文档 | 审计、标注校验、防泄漏划分、manifest、Dataset、IR/SAR 独立增强 | 模型训练、Pipeline 编排、部署适配 |
| 同学 3 场景认知与任务决策 | `scene_understanding/`、`decision/` | Scene Model、Quality Estimator、Decision Model、策略消融 | 检测器训练、增量训练、设备部署 |
| 同学 4 目标检测 | `detection/`、检测训练与评估工具 | `det_ir`、`det_sar`、后处理、mAP、可选结果级融合、ONNX 导出 | 数据划分、任务决策、增量门槛 |
| 同学 5 增量学习 | `incremental/` | Replay、Knowledge Distillation、New-mAP、KRR、候选版本保护 | 基础检测训练、数据清洗、设备后端 |
| 同学 6 部署与性能 | `deployment/` | ONNX 检查、CPU backend、ATC/ACL 模板、Ascend 适配、端到端计时 | 训练算法、标签和 split、任务决策 |

### 3.1 共享文件所有权

| 文件/目录 | 维护人 | 变更要求 |
| --- | --- | --- |
| `common/contracts.py` | 同学 1 | 先更新 `docs/module_contracts.md`，相关上下游共同评审 |
| `README.md` | 同学 1 | 模块负责人可在 PR 中补充，但由同学 1 审核整体一致性 |
| `requirements.txt`、`pyproject.toml` | 同学 1 | PR 必须说明新增依赖的用途和平台影响 |
| `tests/` | 对应模块负责人 | 契约与端到端测试由同学 1 维护 |
| `docs/manifest_schema.md` | 同学 2 | 字段变化需通知同学 1、3、4、5 |
| `artifacts/`、`runs/`、模型权重 | 不进入 Git | 只在报告中记录路径、摘要和复现命令 |

模块负责人可以审阅其他模块，但不要直接在对方目录中加入算法实现。确需跨目录修改时，PR 必须邀请对应负责人共同评审。

## 4. 接口变更流程

任何跨模块字段、枚举、单位、坐标系或错误语义变化，都必须按以下顺序进行：

1. 在 Issue 中写明变更原因、调用方和受影响模块；
2. 先修改 `docs/module_contracts.md`；
3. 同学 1 和直接上下游确认字段、单位与兼容策略；
4. 更新 `common/contracts.py` 和契约测试；
5. 各模块在自己的 PR 中完成适配；
6. 完成端到端测试后合入 `develop`。

禁止某个模块自行设计一套只在本模块使用的 JSON。外部 JSON 使用 `snake_case`；阈值范围为 `[0, 1]`；检测框统一为原图像素坐标 `xyxy`；耗时字段必须带 `_ms` 或 `_s` 单位后缀。

## 5. 数据与模型协作规则

- `classes.txt` 是目标类别的唯一来源，任何脚本不得重复手写检测类别名。
- 场景标签当前仅为 `air/sea/urban/forest`，传感器仅为 `IR/SAR`。
- IR 和 SAR 默认作为独立模态，不假设空间配准。
- 没有明确配对证据时，不做双模态同步增强。
- 晴天、雾天、雨天、遮挡和干扰不是已确认监督标签，只能用于质量评估或定性分析。
- 数据划分必须固定 seed，并保存文件清单和 SHA256。
- 低质量样本不得静默删除；后续通过 `excluded_samples.csv` 记录路径、原因和处理人。
- 增量候选模型未达到 New-mAP/KRR 门槛时，不得覆盖当前稳定模型。
- FPS 统计必须覆盖读取、预处理、场景、决策、检测和后处理完整链路。

## 6. PR 内容要求

PR 描述至少包含：

```markdown
## 模块与负责人
- 模块：
- Issue：
- 调用方：
- 下游依赖：

## 接口
- 输入：
- 输出：
- 是否修改公共契约：否/是（附契约 PR）

## 实现与边界
- 本 PR 做了什么：
- 本 PR 明确没有做什么：

## 验证
- 测试命令：
- 结果：
- Mock/真实样例：

## 数据与模型影响
- classes/split 是否变化：
- 新增产物与保存位置：
- 复现配置和 seed：
```

PR 只提交本模块源码、关联测试和必要文档。不要使用 `git add .` 把整个本地仓库一并提交。

## 7. 合并验收门槛

### 7.1 所有模块共同门槛

- README 写明职责、非职责、输入、输出、运行方式和验收命令；
- 输出符合公共契约；
- 错误不会被静默吞掉；
- 固定随机种子并保存配置；
- 测试通过且不破坏现有 pipeline；
- 不修改原始数据，不提交敏感数据和本机缓存。

### 7.2 模块专项门槛

| 模块 | 合并前最小证据 |
| --- | --- |
| 数据工程 | audit 通过；manifest 行数正确；split 无交叉；image-label 对齐 |
| 场景与决策 | 输出 Scene/Quality/Strategy JSON；分类指标或 baseline 说明；策略可复现 |
| 检测 | IR/SAR 数据来源清楚；输出 DetectionResult；记录 mAP 和配置 |
| 增量学习 | 记录旧类前后 mAP、KRR、新类 New-mAP 和版本决策 |
| 部署 | ONNX 输入输出检查；backend 接口一致；计时口径完整 |
| Pipeline | 单命令完成一次端到端运行并输出 trace、结果和总耗时 |

## 8. 冲突与失败处理

- 合并冲突由任务分支作者基于最新 `develop` 解决；不要通过覆盖文件绕过冲突。
- 上游接口未完成时，使用契约一致的 Mock，不要猜测字段。
- 下游失败时保留明确错误和 `trace_id`；允许使用已定义 fallback，但必须在结果中记录 warning。
- 实验失败也要保留配置、日志摘要和结论，避免团队重复试错。

## 9. 新成员阅读顺序

1. 根目录 `README.md`；
2. 本文档；
3. `docs/module_contracts.md`；
4. 自己模块目录下的 `README.md`；
5. `docs/issue_backlog.md`；
6. 领取 Issue 后从最新 `develop` 创建任务分支。
