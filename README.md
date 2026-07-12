# XA-202601 时变场景快速学习智能体

XA-202601 是六人协作的 Python 单仓库项目，目标是在 IR/SAR 图像上形成可审计、可替换、可部署准备的智能体闭环。岗位分工以队内《XA-202601 时变场景快速学习智能体项目小组分工》为组织依据，以本仓库 Contracts v1 和真实数据审计结果为技术边界。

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

`IncrementalEvaluator` 用于离线比较基础模型和候选增量模型，不放进逐帧在线推理链路。Pipeline 只负责编排和追踪，不替代各岗位的模型算法。

IR 与 SAR 默认独立建模和评估；项目没有空间配准或明确配对证据时，不强行做特征融合或同步增强。

## 当前状态

仓库统一使用四种状态描述，避免把可运行代码等同于正式比赛能力：

- **正式基础**：持续使用的契约、数据工程、适配层和编排逻辑，不因模型替换而删除。
- **reference**：仅用于接口联调、CI、Demo 或消融基线，不代表比赛精度或设备性能。
- **正式模型**：由岗位负责人训练、评估、登记版本并通过 Pipeline 集成验收的实现。
- **待实现**：只有接口、说明或占位结构，尚无可验证实现。

| 区域 | 状态 | 负责人 |
| --- | --- | --- |
| `common/` | Contracts v1 已成为稳定公共导入层，并有契约、Schema、序列化测试 | 同学 1 |
| `data_pipeline/` | 数据审计、固定划分、YOLO 数据集、候选处理、manifest、Dataset 已较成熟 | 同学 2 |
| `tools/` | 数据工具、V1 JSON 入口和 V1 可视化演示入口可用 | 同学 1、2 |
| `scene_understanding/` | 元数据 baseline 已接入 V1；尚无正式训练场景模型 | 同学 3 |
| `decision/` | 质量统计与规则策略 baseline 已接入 V1；尚无正式决策模型 | 同学 3 |
| `detection/` | 参考检测器、YOLO adapter 与后处理已使用 V1；需补独立 IR/SAR 正式检测器 | 同学 4 |
| `incremental/` | 结构化候选选择已接入 V1；尚未实现 Replay、KD 或 EWC | 同学 5 |
| `pipeline/` | PR2 V1 Pipeline、Router fallback、计时、CLI 与集成测试已完成；等待正式模型替换 | 同学 1 |
| `deployment/` | 部署与计时接口规划中；无真实 Ascend 成果声明 | 同学 6 |
| `schemas/` | Contracts v1 JSON Schema 已定义 | 同学 1 |
| `tests/` | 契约、序列化、数据工程和 reference 运行时测试存在 | 全体，集成由同学 1 维护 |
| `datasets_r1_base_train/` | 受限原始数据，只读，不提交、不修改 | 同学 2 管理使用规则 |

PR2 已完成参考运行时迁移：可处理单张真实图像并输出标准 V1 JSON。场景、检测、增量与 Ascend 的正式比赛模型和指标仍需由对应岗位继续交付。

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

开始编码前依次阅读本 README、[模块接口契约](docs/module_contracts.md)、[正式模型接入指南](docs/model_integration_guide.md)、自己的模块 README 和 [任务清单](docs/issue_backlog.md)。先在 Issue 或组内确认自己领取的任务，再开始创建分支。

| 岗位 | 只负责的主目录 | 开发前重点阅读 |
| --- | --- | --- |
| 同学 1 总负责人 | `common/`、`pipeline/` | [pipeline/README.md](pipeline/README.md)、[模块接口契约](docs/module_contracts.md) |
| 同学 2 数据工程 | `data_pipeline/`、数据类 `tools/` | [data_pipeline/README.md](data_pipeline/README.md)、[manifest 字段说明](docs/manifest_schema.md) |
| 同学 3 Scene Agent | `scene_understanding/`、`decision/` | [scene_understanding/README.md](scene_understanding/README.md)、[decision/README.md](decision/README.md) |
| 同学 4 Detector Agent | `detection/` | [detection/README.md](detection/README.md) |
| 同学 5 增量学习 | `incremental/` | [incremental/README.md](incremental/README.md) |
| 同学 6 昇腾部署 | `deployment/` | [deployment/README.md](deployment/README.md) |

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

目前真正可运行的内容、基线与未完成项见各模块 README。`tools/run_demo.py` 与 `tools/run_pipeline_v1.py` 均使用 Contracts v1 参考组件，不代表正式模型指标。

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
