# XA-202601 团队协作与 PR 流程

本文件是仓库唯一的 Git、分支、Pull Request（PR）、冲突与发布操作规范。模块输入输出与 Protocol 只在 [module_contracts.md](module_contracts.md) 定义；任务编号、依赖和验收口径在 [issue_backlog.md](issue_backlog.md) 维护，实时负责人、进度、阻塞和关闭状态在 [GitHub Issues](https://github.com/LH-star/XA-202601-agent-demo/issues) 维护。

## 分支职责

| 分支 | 用途 | 日常成员权限 |
| --- | --- | --- |
| `master` | 已验收的稳定版本 | 受保护；普通成员不得直接推送 |
| `develop` | 团队公共开发基线 | 可拉取；避免直接推送，所有常规改动经 PR 合入 |
| `feat/*`、`fix/*`、`docs/*` | 单一任务的短生命周期分支 | 创建、测试、推送并向 `develop` 发 PR |

常用命名：`feat/data-pipeline`、`feat/scene-decision`、`feat/detectors`、`feat/incremental-learning`、`feat/deployment`、`docs/<topic>`、`fix/<topic>`。不要为每个人建立永久个人分支。

只有同学 1（项目总负责人 / 系统架构设计师）或其指定集成人员发起 `develop -> master` 的发布 PR；普通功能 PR 永远以 `develop` 为目标分支。

## 新成员开始

```powershell
# 克隆项目：得到本地仓库。
git clone https://github.com/LH-star/XA-202601-agent-demo.git

# 进入项目根目录。
cd XA-202601-agent-demo

# 获取远端分支信息。
git fetch origin

# 已有本地 develop 时切换到它。
git switch develop

# 若本地还没有 develop，则建立对 origin/develop 的跟踪分支。
git switch -c develop --track origin/develop
```

上面两条 `git switch` 二选一：本地已有 `develop` 用第一条，否则用第二条。随后创建虚拟环境、安装依赖并运行 `python -m pytest -q`，确认起点正常。

## 领取任务到开发

```powershell
# 切回公共基线。
git switch develop

# 只进行快进同步，避免在本地意外生成合并提交。
git pull --ff-only origin develop

# 从最新基线创建一个只对应当前 Issue 的分支。
git switch -c feat/<module>-<task>
```

开发时只修改自己负责的目录、关联测试和必要 README。跨模块的公共类型必须直接导入 Contracts v1，禁止复制 dataclass 或自行构造同名 JSON 映射。数据、split、标签、原始样本与大模型权重不属于普通模块 PR 的修改范围。

### 阻塞状态

依赖尚未满足的任务必须在 GitHub Issue 添加 `blocked` 标签，并在评论中写清上游 Issue、缺少的产物和解除条件。`blocked` 只表示依赖未满足，不表示任务失败，也不能用来提前关闭任务；依赖满足后由负责人移除标签并记录开始执行的 commit。

当前 #17/#18 依赖 #16 的 canonical IR/SAR sensor views。在 #16 合并并验证数量、split 与 image-label 对应关系前，#17/#18 保持 `blocked`；可以准备配置和适配器测试，但不得自行筛选数据、重新划分或登记正式训练指标。

## 本地验证与提交

```powershell
# 运行全量测试：确认本次改动没有破坏共享基线。
python -m pytest -q

# 检查将要提交的文件。
git status --short
git diff --check

# 仅暂存本模块、测试和必要文档；不要使用 git add .。
git add <模块文件> <测试文件> <文档文件>

# 创建聚焦提交。
git commit -m "feat(<module>): <简短说明>"

# 发布自己的任务分支，供 GitHub 创建 PR。
git push -u origin feat/<module>-<task>
```

提交前应阅读 `git diff --cached`，确认没有误带其他人的改动。没有测试时必须在 PR 中如实说明原因和补测计划，不得伪造通过结果。

## PR 与验收

在 GitHub 创建 PR 时，选择“自己的 `feat/*` / `fix/*` / `docs/*` 分支 -> `develop`”。使用仓库的 PR 模板，说明负责模块、输入输出、Protocol、运行命令、测试结果和 Contracts 影响。PR 正文必须写 `Closes #<Issue 编号>`；合并后由 GitHub 自动关闭对应任务，未关联 Issue 的普通功能 PR 不进入合并队列。

评审清单：

- 改动是否在责任目录和约定公共文件内；
- 是否直接使用 [Contracts v1](module_contracts.md)，且没有重复定义公共 dataclass；
- 是否有聚焦测试、`pytest` 结果与必要 README 更新；
- 是否改变了数据、classes、split、模型文件或运行产物；
- 是否明确失败、fallback、耗时、坐标系和版本信息；
- 是否只解决一个 Issue，且 PR 目标为 `develop`。

同学 1 负责架构、公共契约、进度与交付材料审查，并在满足边界、测试和上下游确认后执行合并。所有模块负责人都可参与跨模块 PR 的评审，并按阶段提交代码版本、配置、指标和报告素材。

## 同步与冲突处理

任务分支落后于 `develop` 时，统一使用 merge，不使用 rebase：

```powershell
# 在自己的任务分支上获取最新团队基线。
git fetch origin

# 合并 develop，保留可审查的冲突解决记录。
git merge origin/develop

# 解决冲突后重新验证，而不是只验证合并前代码。
python -m pytest -q
git diff --check

# 提交本次同步产生的合并结果并推送。
git add <已解决文件>
git commit -m "merge: sync develop"
git push
```

遇到契约冲突先停在 [module_contracts.md](module_contracts.md) 对齐，不要猜测字段。合并后的功能异常必须留下可定位的错误、`trace_id` 和 warning 代码，不能静默吞掉。

## 合并后的清理

确认 PR 已合入 `develop` 后：

```powershell
# 回到最新团队基线。
git switch develop
git pull --ff-only origin develop

# 删除已经合并的本地任务分支。
git branch -d feat/<module>-<task>

# 删除远端同名任务分支；仅在 GitHub 未自动删除时执行。
git push origin --delete feat/<module>-<task>
```

## 上传规则

可以提交：模块源码、小型测试夹具、契约/Schema、配置模板、README、复现命令、指标摘要和数据报告。

禁止提交：`.venv/`、`__pycache__/`、`.pytest_cache/`、原始数据、处理后大数据集、`runs/`、日志缓存、`.pt`、`.pth`、`.onnx`、`.om`、`.engine` 与本机临时输出。不要删除已经有意纳入版本控制的测试夹具；`.gitignore` 只负责未跟踪文件，不能替代审查。

模型结果以文档记录：`model_id`、版本、共享位置、SHA256、训练/导出配置、数据版本、指标、评估时间和负责人。模型文件本身交由约定的共享存储保管。

## 发布门槛

`develop -> master` 前必须有：全量测试、可运行 CPU 演示、契约与 README 一致、数据 split/classes 可追溯、模型与配置可追溯，以及不含数据/权重/缓存/本机绝对路径的变更集。GitHub 上的分支保护和 Required checks 需要由仓库管理员手动配置。
