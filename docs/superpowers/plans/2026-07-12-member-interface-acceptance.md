# Member Interface Acceptance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `docs/issue_backlog.md` into the single actionable task and acceptance entry for students 3, 4, 5, and 6, with consistent links from the root and module READMEs.

**Architecture:** Keep Contracts semantics in `docs/module_contracts.md` and model wiring details in `docs/model_integration_guide.md`. Add role task cards and factual status updates only to `docs/issue_backlog.md`; all READMEs link to those anchors rather than duplicating task state.

**Tech Stack:** Markdown, Python 3.11, pytest, pathlib, regular expressions.

---

### Task 1: Add failing documentation contract tests

**Files:**
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Add a failing test for the single source of truth and task cards**

```python
def test_backlog_is_the_single_task_source_and_defines_member_acceptance_cards():
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    assert "唯一任务领取与进度登记入口" in root
    for heading in [
        "### 同学 3：场景认知与决策交付卡",
        "### 同学 4：目标检测交付卡",
        "### 同学 5：增量学习交付卡",
        "### 同学 6：部署与工程化交付卡",
    ]:
        assert heading in backlog
    for term in ["必须实现的接口", "资源与报告", "验收命令", "PR 必交", "同学 1 集成"]:
        assert backlog.count(term) >= 4
```

- [ ] **Step 2: Add a failing test for module README links and corrected statuses**

```python
def test_member_readmes_link_to_backlog_cards_and_statuses_are_current():
    links = {
        "scene_understanding/README.md": "../docs/issue_backlog.md#同学-3场景认知与决策交付卡",
        "decision/README.md": "../docs/issue_backlog.md#同学-3场景认知与决策交付卡",
        "detection/README.md": "../docs/issue_backlog.md#同学-4目标检测交付卡",
        "incremental/README.md": "../docs/issue_backlog.md#同学-5增量学习交付卡",
        "deployment/README.md": "../docs/issue_backlog.md#同学-6部署与工程化交付卡",
    }
    for name, link in links.items():
        assert link in (ROOT / name).read_text(encoding="utf-8")
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    assert "`W1-S1-01`" in backlog and "Contracts v1 已完成" in backlog
    assert "`W2-S1-01`" in backlog and "CPU V1 reference Pipeline 已完成" in backlog
```

- [ ] **Step 3: Run the new tests and confirm failure**

Run:

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py
```

Expected: FAIL because the unique-entry wording, task card headings, links, and factual status notes do not exist yet.

### Task 2: Make the backlog the actionable source of truth

**Files:**
- Modify: `docs/issue_backlog.md`

- [ ] **Step 1: Clarify document ownership and status rules**

Add text that this file is the only place for task assignment and progress status; Contract semantics remain in `module_contracts.md`, and wiring remains in `model_integration_guide.md`.

- [ ] **Step 2: Add four complete role task cards**

Each card must explicitly include these labels and concrete content:

```text
代码边界
必须实现的接口
输入输出限制
资源与报告
当前任务与依赖
验收命令
PR 必交
同学 1 集成
reference 边界
```

Use the exact public interfaces from `common/interfaces.py`: student 3 implements `SceneAnalyzer`, `QualityEstimator`, and `DecisionEngine`; student 4 implements `Detector`; student 5 implements `IncrementalSelector` and `IncrementalEvaluator`; student 6 adapts ONNX/OM backends to the existing model Contracts and returns `DeploymentBenchmarkResult` for offline benchmarking.

- [ ] **Step 3: Correct factual statuses**

Mark `W1-S1-01` as completed with the note `Contracts v1 已完成`. Mark `W2-S1-01` as completed with the note `CPU V1 reference Pipeline 已完成`. Keep formal scene, decision, detector, incremental, and deployment work incomplete unless repository evidence supports completion.

### Task 3: Link the root and module READMEs

**Files:**
- Modify: `README.md`
- Modify: `scene_understanding/README.md`
- Modify: `decision/README.md`
- Modify: `detection/README.md`
- Modify: `incremental/README.md`
- Modify: `deployment/README.md`

- [ ] **Step 1: Update the root README**

In the reading and documentation navigation sections, describe `docs/issue_backlog.md` as `唯一任务领取与进度登记入口` and direct students to their role card before creating a branch.

- [ ] **Step 2: Add one task-card link to each module README**

Use these exact targets:

```text
../docs/issue_backlog.md#同学-3场景认知与决策交付卡
../docs/issue_backlog.md#同学-4目标检测交付卡
../docs/issue_backlog.md#同学-5增量学习交付卡
../docs/issue_backlog.md#同学-6部署与工程化交付卡
```

Do not copy status tables into module READMEs.

### Task 4: Verify documentation and repository health

**Files:**
- Verify: all files modified by Tasks 1-3

- [ ] **Step 1: Run the focused documentation tests**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py
```

Expected: all tests in `tests/test_collaboration_docs.py` pass.

- [ ] **Step 2: Run the full suite**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
```

Expected: all tests pass with no regression.

- [ ] **Step 3: Check formatting and scope**

```powershell
git diff --check
git status --short
```

Expected: no whitespace errors; only the design, plan, backlog, root README, five module READMEs, and collaboration-doc test are changed. Existing architecture PNG files in the main worktree are absent from this task branch.

- [ ] **Step 4: Commit after user review**

```powershell
git add README.md docs/issue_backlog.md docs/superpowers/specs/2026-07-12-member-interface-acceptance-design.md docs/superpowers/plans/2026-07-12-member-interface-acceptance.md scene_understanding/README.md decision/README.md detection/README.md incremental/README.md deployment/README.md tests/test_collaboration_docs.py
git commit -m "docs: define member interface acceptance tasks"
```
