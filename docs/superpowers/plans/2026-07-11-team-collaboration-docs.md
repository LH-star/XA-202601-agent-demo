# XA-202601 Team Collaboration Documentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish one authoritative Chinese collaboration handbook, module contracts, module-level READMEs, onboarding flow, and a four-week issue backlog for the six-person XA-202601 team.

**Architecture:** Keep `master` and `develop` as long-lived branches and use short-lived task branches for PRs. Preserve the existing Python package layout; document current MVP interfaces separately from target competition interfaces so documentation does not claim unimplemented behavior.

**Tech Stack:** Markdown, Git/GitHub workflow, Python CLI, dataclass/NumPy contracts, JSON Schema examples.

---

### Task 1: Project collaboration handbook

**Files:**
- Create: `docs/team_collaboration.md`

- [ ] Define branch policy, short-lived branch naming, PR flow, directory ownership, cross-module change process, review checklist, and acceptance gates.
- [ ] State that direct pushes to `master` and `develop` are prohibited and generated datasets/weights are excluded from PRs.

### Task 2: Six-role module contracts

**Files:**
- Create: `docs/module_contracts.md`

- [ ] Define each role's responsibilities, non-responsibilities, inputs, outputs, callers, and dependencies.
- [ ] Document current MVP dataclass field names and target competition JSON structures without silently changing runtime code.
- [ ] Provide copyable JSON examples for frame, scene, quality, strategy, detection, incremental evaluation, deployment timing, and pipeline result.

### Task 3: Module-level README files

**Files:**
- Create: `data_pipeline/README.md`
- Create: `scene_understanding/README.md`
- Create: `decision/README.md`
- Create: `detection/README.md`
- Create: `incremental/README.md`
- Create: `deployment/README.md`
- Create: `pipeline/README.md`

- [ ] For every module, document owner, scope, non-scope, upstream/downstream contracts, current entry points, startup or invocation command, mock output, test command, and acceptance conditions.
- [ ] Clearly label unimplemented target deliverables instead of presenting them as complete.

### Task 4: New-member onboarding and four-week backlog

**Files:**
- Modify: `README.md`
- Create: `docs/issue_backlog.md`

- [ ] Add a concise project-wide section that starts from `develop`, creates a short-lived task branch, runs tests, and submits a PR to `develop`.
- [ ] Split weeks 1-4 into assignable issues with owner, dependency, files, deliverable, acceptance command, and PR target.

### Task 5: Documentation verification

**Files:**
- Verify all files above.

- [ ] Check that every referenced local path exists or is explicitly marked as a planned target.
- [ ] Check JSON examples parse successfully.
- [ ] Check that ownership and contract names agree across all documents.
- [ ] Run the existing pytest suite to ensure documentation changes did not disturb the repository.
