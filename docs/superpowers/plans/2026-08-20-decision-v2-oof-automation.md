# Decision V2 OOF Automation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow a GPU-equipped collaborator to produce auditable detector OOF reward evidence and a validation-only Decision v2 promotion comparison using two commands.

**Architecture:** `tools/run_decision_v2_experiment.py` owns immutable-manifest validation, train-only group folds, temporary YOLO data lists, fixed-epoch detector jobs, strict prediction JSONL, and the existing evidence/candidate trainer calls. `tools/evaluate_decision_v2.py` owns only frozen-validation routing and global local mAP50 comparison. Both write solely to the supplied run root and never use canonical test rows.

**Tech Stack:** Python 3.11, PyTorch CUDA, Ultralytics YOLO, existing Contracts v1, existing Decision reward JSONL, pytest, Pillow, PyYAML.

---

### Task 1: Validate and Plan Train-Only OOF Jobs

**Files:**
- Create: `tools/run_decision_v2_experiment.py`
- Create: `tests/test_decision_v2_oof_runner.py`

- [x] Write failing tests for a temporary canonical manifest showing that the dry-run has exactly six OOF jobs plus two full-train jobs, all OOF validation filenames cover only canonical train, no job references a test filename, and CPU-only execution is rejected only with `--execute`.
- [x] Run `& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_decision_v2_oof_runner.py`; expect an import failure.
- [x] Implement strict CSV/hash/path validation; filter the manifest to train rows before calling `build_development_group_folds`; emit deterministic `plan.json` with seed, fold assignments, candidate IDs, manifest SHA256, and explicit `test_used: false`.
- [x] Implement CLI `--dataset`, `--output`, `--device`, `--epochs`, `--fold-count`, `--dry-run`, `--execute`, `--overwrite-artifacts`; reject conflicting modes and CPU execute before writing a run root.
- [x] Run the focused tests; commit `feat: plan decision v2 detector oof jobs`.

### Task 2: Execute Detector Jobs and Write Prediction Contract

**Files:**
- Modify: `tools/run_decision_v2_experiment.py`
- Modify: `tests/test_decision_v2_oof_runner.py`

- [x] Write failing fake-Ultralytics tests proving each candidate trains only its matching sensor from a fold's training rows, uses `val=False`, reads `last.pt`, predicts each unseen fold frame for both candidates, and writes complete train/val prediction JSONL with valid SHA256 provenance.
- [x] Implement temporary YAML/image lists under the run root. Use fixed seed, finite fixed epochs, `val=False`, and `last.pt`; never use canonical val images in an OOF training job.
- [x] Implement train predictions as `cross_fitted` with `fold_<index>` and val predictions as `held_out_validation` with no fold. Require exact complete coverage of canonical train plus val before publishing JSONL.
- [x] Invoke `build_reward_evidence` and write a candidate-only temporary Decision v2 config, then invoke `train_decision_v2`; update `run_report.json` only after every output is valid.
- [x] Run focused tests and `git diff --check`; commit `feat: run decision v2 detector oof experiment`.

### Task 3: Validation-Only Policy Comparison

**Files:**
- Create: `tools/evaluate_decision_v2.py`
- Create: `tests/test_evaluate_decision_v2.py`

- [x] Write failing tests with fake Scene/Quality/Detector components proving val-only manifest loading, shared upstream results, two policy routes, local global mAP50 call, and rejection of a test row or absent candidate artifacts.
- [x] Implement validation image/label hash verification, `RuleBasedPlanner` and `LearnedDecisionEngine` routing, direct `YoloDetector` construction from full-train OOF weights, original-pixel label conversion, and `calculate_map50` use.
- [x] Write CSV/JSON with candidate and rule mAP50, route counts, artifact SHA256, `test_used: false`, and status `candidate_not_promoted` or `promotion_review_required`. Do not update registry or Pipeline.
- [x] Run focused tests and `git diff --check`; commit `feat: compare decision v2 on held-out validation`.

### Task 4: Documentation and Full Regression

**Files:**
- Modify: `decision/README.md`
- Modify: `tests/test_collaboration_docs.py`

- [x] Add a failing documentation test requiring the OOF runner command, `--execute`, and `promotion_review_required` in the decision README.
- [x] Add concise commands and prerequisites: CUDA PyTorch, local bootstrap, scene_v1 artifact, default dry-run, and no test use.
- [x] Run `& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider` and `git diff --check`.
- [x] Commit `docs: describe decision v2 oof automation`.
