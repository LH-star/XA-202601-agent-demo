# Incremental Candidate Class Count Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Permit the Ascend formal Pipeline and its benchmark CLI to run an explicitly selected six-class incremental detector candidate while retaining four classes as the base-model default.

**Architecture:** The formal pipeline already accepts a `class_count` constructor argument and sends it to both Ascend YOLO adapters. The change exposes that existing boundary through the two CLI tools and validates it once at argument parsing. Candidate class semantics remain in the candidate model specification; the frozen `DeploymentBenchmarkResult` schema is not extended. The change does not alter detector IDs, promotion criteria, routing, or base model defaults.

**Tech Stack:** Python 3.11, argparse, pytest, Contracts v1, Ascend ACL adapters.

---

### Task 1: Expose class count through the single-frame Pipeline CLI

**Files:**
- Modify: `tools/run_ascend_pipeline.py`
- Test: `tests/test_ascend_pipeline_cli.py`

- [ ] Write a failing test invoking the parser with `--class-count 6` and asserting that `build_ascend_pipeline` receives `class_count=6`.
- [ ] Run `python -m pytest -q tests/test_ascend_pipeline_cli.py` and confirm it fails because the option is unknown.
- [ ] Add `--class-count`, defaulting to `4`, and pass it unchanged to `build_ascend_pipeline`.
- [ ] Re-run the targeted test and confirm it passes.

### Task 2: Expose class count through the benchmark CLI

**Files:**
- Modify: `tools/benchmark_ascend_pipeline.py`
- Modify: `deployment/ascend/pipeline_benchmark.py`
- Test: `tests/test_ascend_pipeline_benchmark.py`

- [ ] Write a failing test proving `--class-count 6` reaches the Pipeline factory while the benchmark remains schema-valid.
- [ ] Run `python -m pytest -q tests/test_ascend_pipeline_benchmark.py` and confirm it fails before the implementation.
- [ ] Add the option with default `4` and forward it to the factory. Keep candidate class semantics in the versioned model specification rather than extending the frozen benchmark JSON schema.
- [ ] Re-run the targeted test and confirm it passes.

### Task 3: Document the candidate invocation boundary

**Files:**
- Modify: `deployment/README.md`
- Test: `tests/test_collaboration_docs.py`

- [ ] Write a failing documentation regression assertion requiring the six-class candidate command and the no-promotion caveat.
- [ ] Add one concise candidate section with `--class-count 6`; state that four-class base commands omit it and candidates require official New-mAP50/KRR before promotion.
- [ ] Run the documentation test and then the relevant Ascend/Pipeline test set.

### Task 4: Expose class count through detector semantic parity

**Files:**
- Modify: `tools/check_ascend_parity.py`
- Test: `tests/test_ascend_parity.py`

- [ ] Write a failing CLI test invoking `--mode yolo-semantic --class-count 6` and asserting that the semantic comparator receives six classes.
- [ ] Run `python -m pytest -q tests/test_ascend_parity.py` and confirm the parser rejects the option before the implementation.
- [ ] Add `--class-count`, defaulting to `4`, and forward it only to the YOLO semantic comparison call.
- [ ] Re-run the targeted parity tests and confirm they pass.
