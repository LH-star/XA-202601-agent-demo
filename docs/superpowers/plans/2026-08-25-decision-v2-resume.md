# Decision v2 Prediction Resume Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resume Decision v2 evidence and candidate training from an already complete detector prediction artifact without rerunning eight GPU OOF detector jobs.

**Architecture:** Extend the existing OOF runner with a third mutually exclusive mode. Reconstruct the expected plan from the current immutable inputs in a temporary directory, compare it with the stored plan, then reuse the fixed prediction path and existing evidence/candidate/report writers.

**Tech Stack:** Python 3.11, pathlib, tempfile, JSON, existing Decision v2 reward contracts, PyTorch, pytest.

---

### Task 1: Validate Stored Plan and Recovery Inputs

**Files:**
- Modify: `tools/run_decision_v2_experiment.py`
- Test: `tests/test_decision_v2_oof_runner.py`

- [ ] Add a failing test that creates a dry-run plan and proves resume rejects a missing `detector_predictions.jsonl`.
- [ ] Add a failing test that changes the stored plan seed and proves resume rejects it before reading predictions.
- [ ] Add a failing test that combines resume with `overwrite_artifacts=True` and proves the existing run directory remains unchanged.
- [ ] Run the three tests and confirm failures are caused by the absent resume API.
- [ ] Implement strict stored-plan JSON loading, temporary expected-plan reconstruction, normalized output-root comparison, and fixed prediction-file checks.
- [ ] Run the focused tests and confirm they pass.

### Task 2: Continue Evidence and Candidate Training Without YOLO

**Files:**
- Modify: `tools/run_decision_v2_experiment.py`
- Test: `tests/test_decision_v2_oof_runner.py`

- [ ] Add a failing test that first produces valid fake detector predictions, removes downstream outputs, and resumes with a YOLO factory that raises if called.
- [ ] Assert the resumed run creates `decision_v2_evidence.jsonl`, candidate `model.pth`, and `run_report.json` while preserving the prediction SHA256.
- [ ] Run the test and confirm it fails because resume execution is not implemented.
- [ ] Extract the existing evidence/candidate/report tail into a helper accepting a validated prediction path, then call it from both full execution and resume.
- [ ] Keep candidate overwrite disabled so existing non-empty candidate artifacts still fail explicitly.
- [ ] Run all Decision v2 OOF and reward tests.

### Task 3: CLI, Documentation, and Regression

**Files:**
- Modify: `tools/run_decision_v2_experiment.py`
- Modify: `decision/README.md`
- Modify: `tests/test_decision_v2_oof_runner.py`
- Modify: `tests/test_collaboration_docs.py`

- [ ] Add a failing CLI test requiring `--resume-from-predictions` to return the existing run report without invoking CUDA detection.
- [ ] Add `--resume-from-predictions` to the mutually exclusive mode group and reject its use with `--overwrite-artifacts`.
- [ ] Add the exact recovery command and warnings against deleting the run root or using overwrite to `decision/README.md`.
- [ ] Update documentation consistency tests for the new command.
- [ ] Run focused tests, full `pytest -q -p no:cacheprovider`, and `git diff --check`.
- [ ] Commit the implementation and create a PR targeting `develop`.
