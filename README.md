# XA-202601 时变场景快速学习智能体

XA-202601 是六人协作的 Python 单仓库项目，目标是在 IR/SAR 图像上形成可审计、可替换、可部署准备的智能体闭环。岗位分工以队内《XA-202601 时变场景快速学习智能体项目小组分工》为组织依据，以本仓库 Contracts v1 和真实数据审计结果为技术边界。

```text
IR/SAR input -> data engineering -> Scene Agent
-> Detector Agent -> incremental learning -> Ascend deployment
```

IR 与 SAR 默认独立建模和评估；项目没有空间配准或明确配对证据时，不强行做特征融合或同步增强。

## 当前状态

| 区域 | 状态 | 负责人 |
| --- | --- | --- |
| `common/` | Contracts v1 已定义并有契约测试；旧 MVP 运行时尚未迁移 | 同学 1 |
| `data_pipeline/` | 数据审计、固定划分、YOLO 数据集、候选处理、manifest、Dataset 已较成熟 | 同学 2 |
| `tools/` | 数据工具与旧 MVP 演示入口可用 | 同学 1、2 |
| `scene_understanding/` | 元数据/图像统计 baseline；尚无正式训练场景模型 | 同学 3 |
| `decision/` | 规则策略 baseline；尚未接入 Contracts v1 pipeline | 同学 3 |
| `detection/` | smoke/YOLO 适配与后处理基础存在；需补独立 IR/SAR 正式检测器 | 同学 4 |
| `incremental/` | 仅候选样本缓冲；尚未实现 Replay、KD 或 EWC | 同学 5 |
| `pipeline/` | 旧 MVP 演示链路存在；PR2 的 v1 迁移尚未实现 | 同学 1 |
| `deployment/` | 部署与计时接口规划中；无真实 Ascend 成果声明 | 同学 6 |
| `schemas/` | Contracts v1 JSON Schema 已定义 | 同学 1 |
| `tests/` | 契约、序列化、数据工程和 MVP 测试存在 | 全体，集成由同学 1 维护 |
| `datasets_r1_base_train/` | 受限原始数据，只读，不提交、不修改 | 同学 2 管理使用规则 |

`develop` 已包含 Contracts v1 定义；PR2 的运行时迁移、路由和端到端行为尚未开始实现。

## 六人岗位分工

| 负责人 | 正式岗位 | 代码边界 | 核心责任与评分对应 |
| --- | --- | --- | --- |
| 同学 1 | 项目总负责人 / 系统架构设计师 | `common/`、`pipeline/`、根文档、集成测试 | 统一架构和接口、进度协调、材料与答辩统筹、最终集成 |
| 同学 2 | 多模态数据工程师 | `data_pipeline/`、数据类 `tools/`、数据文档 | 全项目数据源头；审计、划分、格式、增强、Dataset 与数据资源说明 |
| 同学 3 | 场景认知模型负责人（Scene Agent） | `scene_understanding/`、`decision/` | 场景模型、质量评估和场景指令；对应场景理解与多模态创新 |
| 同学 4 | 目标检测模型负责人（Detector Agent） | `detection/` | 基础检测 mAP（30 分）、场景自适应检测、推理与 ONNX 导出 |
| 同学 5 | 增量学习负责人 | `incremental/` | New-mAP + KRR（20 分）、Replay/KD/EWC 对比与增量报告 |
| 同学 6 | 昇腾 310B 部署与工程化负责人 | `deployment/` | 端侧 FPS（10 分）、ONNX/OM、CANN/ATC/ACL、硬件 Demo 与性能报告 |

`pipeline/` 是跨模块编排层；`tools/` 是公共命令入口。任何跨边界字段都以 [Contracts v1](docs/module_contracts.md) 为准，不得在模块内重新定义 `FrameMeta`、`ImageInput`、`SceneResult`、`QualityResult`、`StrategyResult`、`DetectionRequest`、`DetectionResult`、`IncrementalSelectionResult`、`IncrementalEvaluationResult`、`DeploymentTimingResult` 或 `PipelineResult`。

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

## 第一次上手完整流程（Windows PowerShell）

### 1. 先确认自己负责哪个模块

所有成员开始编码前按下面顺序阅读：

1. 本 README：了解项目状态、六人分工和代码目录；
2. [团队协作说明](docs/team_collaboration.md)：了解分支、提交、PR 和冲突处理；
3. [模块接口契约](docs/module_contracts.md)：了解 Contracts v1、输入输出和调用边界；
4. 自己模块的 README：了解已有代码、未完成事项、运行方式和验收标准；
5. [任务清单](docs/issue_backlog.md)：确认要领取的 Issue、依赖和交付物。

| 岗位 | 开发前重点阅读 |
| --- | --- |
| 同学 1 项目总负责人 | [pipeline/README.md](pipeline/README.md)、[模块接口契约](docs/module_contracts.md) |
| 同学 2 数据工程 | [data_pipeline/README.md](data_pipeline/README.md)、[manifest 字段说明](docs/manifest_schema.md) |
| 同学 3 Scene Agent | [scene_understanding/README.md](scene_understanding/README.md)、[decision/README.md](decision/README.md) |
| 同学 4 Detector Agent | [detection/README.md](detection/README.md)、数据工程交付说明 |
| 同学 5 增量学习 | [incremental/README.md](incremental/README.md)、增量 manifest |
| 同学 6 昇腾部署 | [deployment/README.md](deployment/README.md)、场景/检测模型导出约定 |

### 2. 克隆仓库并进入 `develop`

```powershell
# 获取项目代码。
git clone https://github.com/LH-star/XA-202601-agent-demo.git
cd XA-202601-agent-demo

# 获取远端分支信息。
git fetch origin

# 已有本地 develop 时直接切换。
git switch develop

# 如果提示本地没有 develop，改用下面这条建立跟踪分支。
git switch -c develop --track origin/develop

# 确认当前分支和工作区状态。
git branch --show-current
git status --short
```

两条 `git switch` 命令只执行成功的那一条。日常开发不在 `master` 上进行，也不直接向 `develop` 推送。

### 3. 建立 Python 环境

```powershell
# 创建项目独立环境。
python -m venv .venv

# 激活环境。
.\.venv\Scripts\Activate.ps1

# 更新 pip 并安装项目依赖。
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

每次重新打开 PowerShell 后，需要再次执行 `.\.venv\Scripts\Activate.ps1`。`.venv/` 是本机环境，不得提交 Git。

### 4. 验证公共基线

```powershell
# 运行全量测试，确认本地环境和 develop 基线正常。
python -m pytest -q

# 确认测试没有产生需要提交的本机文件。
git status --short
```

如果刚克隆的 `develop` 测试失败，先记录 Python 版本、完整错误和失败测试，不要在故障基线上直接开始算法开发。

### 5. 了解目前真正能运行的内容

- 数据工程审计、划分、YOLO 数据集生成、候选处理、manifest 和 Dataset 已有可运行代码，具体命令见 [数据工程 README](data_pipeline/README.md)。
- Contracts v1、Protocol、JSON Schema 和安全序列化已经定义并有测试，但正式业务 Pipeline 尚未迁移。
- 当前 `tools/run_demo.py` 是旧契约 MVP，只用于验证单图读取、规则决策、基准/YOLO 适配、JSON 和可视化链路，不代表正式模型精度。

有本地测试图像和 `classes.txt` 时，可以运行旧 MVP 冒烟演示：

```powershell
python -m tools.run_demo `
  --image "<IR 或 SAR 图像路径>" `
  --classes "<classes.txt 路径>" `
  --output artifacts\demo_result.png
```

### 6. 从最新 `develop` 创建个人任务分支

```powershell
# 每次领取新任务前都回到最新公共基线。
git switch develop
git pull --ff-only origin develop

# 一个分支只解决一个 Issue。
git switch -c feat/<module>-<task>
```

分支示例：

```text
feat/data-pipeline-audit
feat/scene-agent-baseline
feat/detector-ir-training
feat/incremental-replay
feat/deployment-onnx-check
fix/pipeline-contract-mismatch
docs/competition-report
```

### 7. 在自己的目录内开发

- 同学 1：`common/`、`pipeline/` 和公共文档；
- 同学 2：`data_pipeline/` 和数据类 `tools/`；
- 同学 3：`scene_understanding/`、`decision/`；
- 同学 4：`detection/`；
- 同学 5：`incremental/`；
- 同学 6：`deployment/`。

新增业务实现必须使用 [Contracts v1 过渡期规则](docs/module_contracts.md#contracts-v1-过渡期导入规则)，不得复制公共 dataclass 或自行发明另一套 JSON。跨目录修改、公共契约修改、classes/split 修改都要先在 Issue 中说明并由同学 1 和直接上下游评审。

原始数据、处理后大数据集、模型权重、`.venv/`、`runs/`、缓存和设备日志不得提交仓库。模型成果只记录共享位置、SHA256、配置、数据版本、指标和负责人。

### 8. 开发完成后本地验收

```powershell
# 先按模块关键词运行相关测试；关键词示例：dataset、scene、yolo、contract。
python -m pytest -q tests -k "<模块关键词>"

# 模块 README 给出明确测试文件时，优先执行其中的精确命令。

# 最后运行全量测试。
python -m pytest -q

# 检查空白错误、变更范围和工作区状态。
git diff --check
git diff
git status --short
```

如果模块暂时没有对应测试文件，必须新增聚焦测试，或在 PR 中明确测试阻塞原因。README 中的“当前状态”和运行命令也必须与真实实现同步。

### 9. 只提交本次任务文件

```powershell
# 明确列出本模块代码、测试和必要文档；不要使用 git add .。
git add <模块文件> <测试文件> <必要文档>

# 再次检查即将提交的内容。
git diff --cached

# 创建聚焦提交。
git commit -m "feat(<module>): <简短说明>"

# 推送个人任务分支。
git push -u origin feat/<module>-<task>
```

提交信息可使用 `feat`、`fix`、`test`、`docs` 或 `refactor`，但一个提交和一个 PR 应围绕同一项任务。

### 10. 创建 Pull Request

在 GitHub 创建 PR 时必须选择：

```text
base: develop
compare: 个人 feat/fix/docs 分支
```

按照仓库 PR 模板填写负责模块、目标、改动文件、实现的 Protocol、输入输出、运行命令、测试结果和 Contracts 影响。普通成员不要把 PR 目标选为 `master`；只有同学 1 或指定集成人员发起 `develop -> master` 发布 PR。

### 11. PR 期间同步 `develop`

任务分支落后或发生冲突时统一使用 merge，不使用 rebase：

```powershell
git fetch origin
git merge origin/develop

# 解决冲突后重新测试并提交同步结果。
python -m pytest -q
git diff --check
git add <已解决文件>
git commit -m "merge: sync develop"
git push
```

接口冲突不能靠覆盖文件解决，应回到 `docs/module_contracts.md` 对齐字段和调用责任。

### 12. PR 合并后的清理

```powershell
# 返回并更新公共基线。
git switch develop
git pull --ff-only origin develop

# 删除已合并的本地任务分支。
git branch -d feat/<module>-<task>

# GitHub 未自动删除远端分支时再执行。
git push origin --delete feat/<module>-<task>
```

新人完成第一次任务的最低闭环是：能解释自己的模块边界、在个人分支完成改动、测试通过、只提交负责文件，并通过 PR 合入 `develop`。

## 文档导航

从分支同步、开发到 PR 的操作以 [团队协作说明](docs/team_collaboration.md) 为唯一入口；本页只提供项目导航。

| 文档 | 用途 |
| --- | --- |
| [docs/team_collaboration.md](docs/team_collaboration.md) | 从同步 `develop`、开发、测试到 PR、冲突处理和发布的唯一 Git 流程 |
| [docs/module_contracts.md](docs/module_contracts.md) | Contracts v1 类型、Protocol、JSON/序列化和迁移边界 |
| [docs/xa-202601-two-layer-architecture-v2.png](docs/xa-202601-two-layer-architecture-v2.png) | 业务流程图与模块交互图；包含当前完成度、接口和硬件流转链路 |
| [docs/issue_backlog.md](docs/issue_backlog.md) | 第 1-4 周可领取任务与当前进度 |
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
