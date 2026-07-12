# 根 README 与模块契约增强设计

## 1. 目标

在不新增日常入口文档、不改变现有代码架构的前提下，完善项目的两层说明体系：

- 根 `README.md` 作为新成员第一次进入项目的操作入口；
- `docs/module_contracts.md` 作为六个岗位开发和集成时使用的详细执行契约。

最终效果是：成员先通过根 README 确认项目链路、岗位边界、数据初始化和 Git 流程，再进入模块契约查找精确的调用方、输入输出、资源交付和验收方法。

## 2. 当前问题

当前文档总量充足，Contracts v1、模型接入、任务清单、协作规则和模块 README 已经分层存在，但仍有以下问题：

1. 根 README 的六人分工偏职责描述，缺少调用方、输入、输出和最小验收入口的统一速查表。
2. `docs/module_contracts.md` 对公共类型、路由和 fallback 说明较强，但各岗位章节没有使用相同的交接模板。
3. 模块输入输出示例集中在 PipelineResult，成员难以快速找到自己模块的最小调用方式。
4. 模型权重、配置、SHA256、指标和版本登记要求主要位于模型接入指南，没有在模块契约中形成统一交付清单。
5. 文档提到 PR3 将增加 CI，但当前仓库没有 GitHub Actions，状态表述需要与实际仓库一致。
6. `IncrementalEvaluator` 的结果 Contract 和公共 Protocol 已定义，但当前没有具体 Evaluator 实现，需要明确区分“接口完成”和“业务实现完成”。

## 3. 文档职责

### 3.1 根 README

根 README 负责回答第一次上手时最常见的问题：

- 项目解决什么问题；
- 在线和离线链路如何衔接；
- 当前哪些是正式基础、reference、正式模型或待实现；
- 六个岗位分别写在哪里、被谁调用、依赖谁；
- 第一次如何安装、测试和初始化固定数据划分；
- 如何领取任务、创建分支、提交 PR 和同步合并结果；
- 进一步查看哪份详细文档。

根 README 不重复完整 JSON Schema、长篇模型接入代码和每个字段的全部约束。

### 3.2 模块契约

`docs/module_contracts.md` 负责回答开发和集成时的精确问题：

- 每个模块的职责和非职责；
- 调用方和被调用方；
- Python Protocol 或公共方法签名；
- 输入和输出 Contract；
- 最小调用示例；
- 模型、配置、哈希、指标和版本的交付格式；
- 错误、warning 和 fallback 责任；
- 当前 reference 实现、正式替换位置和退役条件；
- 模块验收命令。

字段的机器可校验真源仍是 `common/contracts_v1.py` 和 `schemas/*.schema.json`，契约文档不得复制出另一套定义。

## 4. 根 README 改造

根 README 保留现有在线/离线说明、数据 bootstrap、Git 流程和文档导航，并进行以下增强：

### 4.1 增加模块交接速查表

速查表统一包含：

```text
岗位
主目录
上游/调用方
下游/调用对象
主要输入
主要输出
当前状态
最小验收入口
```

速查表只写 Contract 名称和命令入口，详细字段链接至模块契约。

### 4.2 增加正式交付物速查

明确模型岗位交付至少包含：

```text
model_id
version
代码位置
配置位置
权重共享位置
sha256
数据版本
指标
复现命令
负责人
```

大模型权重、原始数据、`artifacts/` 和 `runs/` 不提交 Git。

### 4.3 增加统一验收入口

根 README 给出公共验收命令和各岗位入口链接，但不复制模块内所有训练命令。公共命令包括：

```powershell
python -m pytest -q
python -m tools.bootstrap_local_data --source "<本机原始数据目录>"
python -m tools.run_pipeline_v1 --image "<本机图像路径>"
```

命令中的占位符必须明确标注需要替换。

## 5. 模块契约改造

### 5.1 文档开头

增加文档职责关系和契约真源说明：

- 根 README：第一次上手；
- `docs/module_contracts.md`：模块执行契约；
- `docs/model_integration_guide.md`：正式模型资源接入；
- `docs/issue_backlog.md`：唯一任务和状态入口；
- 模块 README：模块内部文件、命令和 reference 生命周期；
- JSON Schema：机器校验真源。

### 5.2 系统调用链

保留现有在线 Pipeline 顺序，并补充离线数据、训练、评估和模型晋级链路。明确：

- Dataset 和 manifest 不进入在线 JSON；
- 在线 Pipeline 不调用 `IncrementalEvaluator`；
- Detector 只消费 `ImageInput` 和 `DetectionRequest`；
- Router 只解析 `detector_id`；
- 部署计时和离线 benchmark 分离。

### 5.3 统一模块模板

对系统集成、数据工程、场景/决策、检测、增量和部署六个岗位分别采用以下模板：

```text
模块定位
负责
不负责
代码目录
调用方
调用对象
Protocol / 方法签名
输入
输出
最小 Python/CLI 示例
资源交付
错误与 fallback
当前状态与 reference 边界
正式替换位置
验收命令
```

### 5.4 示例规则

- 内部 Python 模块使用 Python 示例，不虚构 HTTP API。
- 数据工具和 Pipeline 入口使用 PowerShell CLI 示例。
- JSON 示例只展示关键字段，并链接对应 Schema。
- 示例中的类别、scene 和 sensor 只能使用已确认值。
- 不把天气、遮挡、干扰或 IR/SAR 配对关系写成真实监督事实。

### 5.5 状态真实性

文档统一使用：

- `正式基础`：契约、适配层、编排和数据工程等持续使用部分；
- `reference`：接口联调和 CI 基线，不代表比赛指标；
- `正式模型`：经过固定 test split 评估并登记资源的模型；
- `待实现`：只有契约、说明或任务。

当前文档必须如实记录：

- Contracts v1、数据工程和 reference Pipeline 已完成；
- 场景、决策、检测和增量仍包含 reference 或待实现部分；
- 部署没有真实 Ascend 实测；
- GitHub Actions 尚未实现；
- `IncrementalEvaluator` 的结果 Contract 和公共 Protocol 已定义，但正式 Evaluator、Replay/KD/EWC 与指标报告尚未完成。

## 6. 不采用的设计

本次不采用以下做法：

1. 不把内部模型模块改造成 HTTP 微服务。
2. 不要求每个模块提供 `GET /health` 或 curl 示例。
3. 不新增另一份任务清单或成员入口 README。
4. 不把 11 份 JSON Schema 全文复制进 Markdown。
5. 不在文档任务中实现同学 3 至同学 6 的正式算法。
6. 不将 reference 输出描述为正式比赛结果。

## 7. 一致性与测试

更新 `tests/test_collaboration_docs.py`，至少检查：

1. 根 README 包含模块交接速查、公共验收和详细契约链接。
2. 模块契约包含六个岗位的统一交接字段。
3. 文档明确 Python 内部接口，不要求虚构 HTTP 服务。
4. 文档明确 `IncrementalEvaluator` 已有 Contract/Protocol、尚无正式实现的当前状态。
5. 文档不声称 GitHub Actions 或 Ascend 实测已经完成。
6. 文档引用的本地路径存在。

最终执行：

```powershell
python -m pytest -q tests/test_collaboration_docs.py
python -m pytest -q
git diff --check
```

## 8. 完成标准

完成后，新成员只阅读根 README 即可完成首次环境和数据初始化，并能找到自己岗位的代码和验收入口；进入 `docs/module_contracts.md` 后，可以在一个模块章节内确定调用关系、输入输出、示例、资源交付、fallback 和正式替换条件，不需要在多份文档之间猜测接口。
