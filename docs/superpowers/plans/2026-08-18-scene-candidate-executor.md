# Scene Candidate Executor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run and rank development-only scene candidates across deterministic group folds without consuming test data.

**Architecture:** Candidate specifications and report ranking live in `scene_understanding/candidate_experiments.py`; `preprocessing.py` supplies the two image-only train transforms; `run_candidate_experiments.py` exposes dry-run and real CPU training. The executor reuses canonical scene manifest validation and the existing ResNet18 builder but does not touch formal artifacts.

**Tech Stack:** Python 3.11, PyTorch, TorchVision, scikit-learn, pytest.

---

### Task 1: Candidate and ranking contract

**Files:**
- Create: `tests/test_scene_candidate_experiments.py`
- Create: `scene_understanding/candidate_experiments.py`

- [ ] Write failing tests for the two fixed candidate IDs, deterministic
  ranking, lexical tie breaking, and rejection of non-finite metrics.
- [ ] Run `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_scene_candidate_experiments.py` and confirm import failure.
- [ ] Implement frozen candidate and metrics dataclasses plus report ranking.
- [ ] Re-run the focused test and confirm it passes.

### Task 2: Image-only robust candidate transform

**Files:**
- Modify: `scene_understanding/preprocessing.py`
- Modify: `tests/test_scene_candidate_experiments.py`

- [ ] Add a failing test that the baseline and robust transforms both return a
  finite `1x224x224` tensor and unknown candidate IDs fail.
- [ ] Implement `build_scene_candidate_train_transform(candidate_id)` using
  existing baseline augmentation and bounded brightness/contrast jitter only
  for `scene_robust_intensity`.
- [ ] Run the focused test and confirm it passes.

### Task 3: Fold plan, training executor, and CLI

**Files:**
- Create: `scene_understanding/run_candidate_experiments.py`
- Modify: `scene_understanding/candidate_experiments.py`
- Modify: `tests/test_scene_candidate_experiments.py`

- [ ] Add failing tests for a dry-run report: exactly six candidate/fold jobs,
  `test_used=false`, and no model artifact paths.
- [ ] Implement dry-run planning and JSON serialization; real mode maps only
  group-fold filenames into `MultiModalManifestDataset`, trains fresh models,
  records fold Macro-F1 and `IR_air` recall, then ranks candidates.
- [ ] Run focused tests and `tests/test_scene_group_validation.py`.

### Task 4: Verify and commit

**Files:**
- Create: `docs/superpowers/specs/2026-08-18-scene-candidate-executor-design.md`
- Create: `docs/superpowers/plans/2026-08-18-scene-candidate-executor.md`
- Create: `scene_understanding/candidate_experiments.py`
- Create: `scene_understanding/run_candidate_experiments.py`
- Modify: `scene_understanding/preprocessing.py`
- Create: `tests/test_scene_candidate_experiments.py`

- [ ] Run `& "..\\..\\.venv\\Scripts\\python.exe" -m pytest -q -p no:cacheprovider`.
- [ ] Run `git diff --check` and confirm only the listed source/test/hidden
  engineering records are tracked changes.
- [ ] Commit with `git commit -m "feat: add scene candidate executor"`.
