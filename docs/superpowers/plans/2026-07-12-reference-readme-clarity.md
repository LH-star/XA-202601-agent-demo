# Reference README Clarity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让根 README 与七个模块 README 准确区分正式基础、reference、正式模型和待实现内容，并明确 reference 退役条件。

**Architecture:** 不移动运行代码；通过统一文档段落和自动检查约束状态术语、稳定导入入口与退役规则。数据 manifest 路径问题仅登记为独立后续任务。

**Tech Stack:** Markdown、Python、pytest

---

### Task 1: 锁定 README 一致性规则

**Files:**
- Modify: `tests/test_collaboration_docs.py`

- [x] **Step 1: 写失败测试**

新增测试，遍历七个模块 README，要求每个文件包含 `MVP/reference 边界` 和 `退役条件`，且不得包含 `from common.contracts_v1 import`。

```python
def test_module_readmes_define_reference_boundaries_and_use_stable_imports():
    module_readmes = [
        "data_pipeline/README.md",
        "scene_understanding/README.md",
        "decision/README.md",
        "detection/README.md",
        "incremental/README.md",
        "deployment/README.md",
        "pipeline/README.md",
    ]
    for name in module_readmes:
        content = (ROOT / name).read_text(encoding="utf-8")
        assert "## MVP/reference 边界" in content
        assert "退役条件" in content
        assert "from common.contracts_v1 import" not in content
```

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest -q tests/test_collaboration_docs.py -p no:cacheprovider`

Expected: FAIL，因为模块 README 尚未统一包含边界段落，且五个示例仍使用版本化导入。

### Task 2: 修正根 README 与模块 README

**Files:**
- Modify: `README.md`
- Modify: `data_pipeline/README.md`
- Modify: `scene_understanding/README.md`
- Modify: `decision/README.md`
- Modify: `detection/README.md`
- Modify: `incremental/README.md`
- Modify: `deployment/README.md`
- Modify: `pipeline/README.md`

- [x] **Step 1: 增加统一状态说明**

在根 README 说明正式基础、reference、正式模型和待实现四种状态；将“数据工程 MVP”解释为已升级的正式数据工程 v1。

- [x] **Step 2: 修正状态矛盾和导入示例**

Decision README 改为“v1 reference QualityEstimator 已接入”；Incremental README 改为“在线 reference Selector 已完成、离线 Evaluator 未完成”；所有业务示例改为 `from common.contracts import ...`。

- [x] **Step 3: 为每个模块增加边界与退役条件**

每个模块新增 `## MVP/reference 边界`，写明当前文件分类、是否被 Pipeline 使用、禁止用途和精确退役门槛。Pipeline CLI 改称“V1 参考联调入口”。

- [x] **Step 4: 运行文档测试确认通过**

Run: `python -m pytest -q tests/test_collaboration_docs.py -p no:cacheprovider`

Expected: PASS。

### Task 3: 全量验证与提交

**Files:**
- Verify: all modified Markdown and tests

- [x] **Step 1: 扫描残留错误导入和状态用语**

Run: `rg -n "from common\.contracts_v1 import|QualityEstimator 的 v1 接入.*尚待|在线 Selector.*未完成|正式 V1 单图 JSON 入口" README.md data_pipeline scene_understanding decision detection incremental deployment pipeline`

Expected: 无匹配。

- [x] **Step 2: 运行全量测试**

Run: `python -m pytest -q -p no:cacheprovider`

Expected: 全部通过。

- [ ] **Step 3: 检查变更并提交**

```powershell
git diff --check
git status --short
git add README.md data_pipeline/README.md scene_understanding/README.md decision/README.md detection/README.md incremental/README.md deployment/README.md pipeline/README.md tests/test_collaboration_docs.py docs/superpowers/plans/2026-07-12-reference-readme-clarity.md
git commit -m "docs: clarify reference runtime lifecycle"
```
