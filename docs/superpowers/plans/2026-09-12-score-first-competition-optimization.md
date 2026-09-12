# Score-First Competition Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Preserve the verified base-system floor, use only official R2 training material to select one auditable six-class incremental candidate, and prepare the three official result sets and Ascend evidence without treating local proxy scores as official scores.

**Architecture:** Keep `configs/competition_acceptance_v2.yaml` deliberately pending while the optimized-base lineage is not fully evidenced. Add a small, deterministic R2 candidate-selection layer that consumes only explicitly declared R2 validation metrics and produces an immutable recommendation report. The selected candidate is then exported to ONNX/OM and bound to the profile only after GPU and 310B evidence exists.

**Tech Stack:** Python 3.10+, JSON, YAML, pytest, existing `incremental/`, `deployment/`, `tools/`, Ascend ACL/ATC external runtime.

---

### Task 1: Preserve the current verified baseline and make the identity blocker explicit

**Files:**
- Modify: `configs/competition_acceptance_v2.yaml`
- Modify: `docs/metrics/project_readiness_v1.json`
- Test: `tests/test_competition_acceptance.py`

**Step 1: Write the failing test**

Add a test that asserts the pending profile cannot be promoted until the declared optimized base detector identity and the actual base detector identity match.

**Step 2: Run test to verify it fails**

Run: `& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_competition_acceptance.py`

**Step 3: Write minimal implementation**

Do not silently change model IDs or hashes. Record the provenance blocker with the required evidence: optimized base PT/ONNX/OM hashes, source training report, and matching model registry entry.

**Step 4: Run test to verify it passes**

Run: `& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_competition_acceptance.py`

**Step 5: Commit**

```powershell
git add configs/competition_acceptance_v2.yaml docs/metrics/project_readiness_v1.json tests/test_competition_acceptance.py
git commit -m "docs: record optimized base identity freeze blocker"
```

### Task 2: Add a deterministic R2-only candidate selection contract

**Files:**
- Create: `incremental/candidate_selection.py`
- Create: `tools/select_incremental_candidate.py`
- Create: `incremental/configs/round_1_candidate_selection.yaml`
- Create: `tests/test_incremental_candidate_selection.py`
- Modify: `incremental/README.md`

**Step 1: Write failing tests**

Cover: only `incremental_round_1` validation metrics are accepted; a candidate using `base_test`, `test`, or an undeclared data version is rejected; ranking prioritizes new-class R2 validation mAP, then old-class proxy, then lower update latency; candidates within `0.005` new mAP use old-class proxy as the tie-breaker.

**Step 2: Run test to verify it fails**

Run: `& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_incremental_candidate_selection.py`

**Step 3: Implement minimally**

Implement typed parsing and deterministic ranking. Emit a JSON report with selected/rejected candidates, selection evidence, forbidden-data assertions, and `official_metrics_required: true`. The CLI must never run a test set or overwrite an existing report without an explicit overwrite flag.

**Step 4: Run focused tests**

Run: `& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_incremental_candidate_selection.py`

**Step 5: Commit**

```powershell
git add incremental/candidate_selection.py tools/select_incremental_candidate.py incremental/configs/round_1_candidate_selection.yaml tests/test_incremental_candidate_selection.py incremental/README.md
git commit -m "feat: add R2-only incremental candidate selection"
```

### Task 3: Package the GPU candidate matrix and recovery evidence

**Files:**
- Create: `docs/GPU_INCREMENTAL_SCORE_SPRINT.md`
- Modify: `docs/issue_backlog.md`
- Modify: `README.md`

**Step 1: Write the operator procedure**

Document C0/C1/C2 as no more than three R2-only candidates per sensor: current KD/LwF baseline, stronger KD, and weaker KD. State fixed seed, source-only R2 material, no R1 images/labels for selection, required returned artifacts, and the selection command from Task 2.

**Step 2: Add recovery checks**

Require each returned handoff to include checkpoint/ONNX SHA256, training metadata, R2 validation metric JSON, finite output smoke, new-class saturation check, and preprocessing mode evidence.

**Step 3: Verify documentation references**

Run: `& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py`

**Step 4: Commit**

```powershell
git add docs/GPU_INCREMENTAL_SCORE_SPRINT.md docs/issue_backlog.md README.md
git commit -m "docs: add R2 incremental score sprint handoff"
```

### Task 4: Train and select on the GPU machine (external execution)

**Files:**
- Generate: `artifacts/models/incremental/round_1_score_sprint/<candidate>/...`
- Generate: `artifacts/experiments/incremental_round_1_selection.json`

**Step 1: Prepare source data**

Run `python -m incremental.official_round` against only the official R2 training release; retain its source snapshot and isolated IR/SAR views.

**Step 2: Run C0, C1, C2**

Use the GPU guide's fixed C0/KD baseline, C1/strong KD and C2/weak KD matrix. Do not use R1 images or labels for gradient updates, early stopping, threshold selection, or candidate ranking.

**Step 3: Produce validation-only evidence**

Each candidate returns per-sensor R2 validation new-class mAP, old-class proxy/teacher drift, latency, model identities, ONNX export, and preprocessing metadata.

**Step 4: Select one candidate**

Run `python -m tools.select_incremental_candidate --config incremental/configs/round_1_candidate_selection.yaml --metrics <gpu-metrics.json> --output artifacts/experiments/incremental_round_1_selection.json`.

**Step 5: Acceptance**

The report has exactly one selected candidate per sensor, declares only R2 validation selection evidence, and marks official New-mAP/KRR as pending.

### Task 5: Bind the selected base/incremental pair and verify Ascend deployment

**Files:**
- Modify: `configs/model_registry.yaml`
- Modify: `configs/competition_acceptance_v2.yaml` or create `configs/competition_acceptance_final.yaml`
- Generate: `artifacts/deployment/ascend310b4/...`
- Test: `tests/test_competition_acceptance.py`

**Step 1: Export and verify models**

Export selected base and incremental checkpoints to ONNX; verify CPU ONNX parity; convert each to Ascend 310B4 OM; save hashes and ATC logs.

**Step 2: Establish the identity pair**

The base state must name the exact optimized base model used to initialize its selected incremental candidate. Do not reuse legacy `det_*_v1` identity labels for optimized-base OM files.

**Step 3: Verify semantics and full flow**

Run raw tensor and YOLO semantic parity, anonymous AUTO routing, output writer checks, then `benchmark_ascend_submission` over one fresh unique-image set three times. Preserve each report and NPU monitor log.

**Step 4: Acceptance**

Profile validation passes for the identity pair but stays `candidate_pending_official_metrics` until official prediction results are evaluated.

### Task 6: Final official-test and submission closeout (external release-dependent)

**Files:**
- Generate: three official prediction directories
- Generate: `artifacts/metrics/official/*.json`
- Modify: `configs/competition_acceptance_final.yaml`
- Generate: final submission ZIP

**Step 1: Generate three outputs from the frozen profile**

1. Base model on base test.
2. Incremental model on base test.
3. Incremental model on incremental test.

**Step 2: Invoke the organizer evaluator unchanged**

Use `tools.evaluate_official_submission` with the supplied `evaluate_tzb.py`; archive its reports and prediction inventory.

**Step 3: Gate promotion**

Promote only if New-mAP/KRR are official-evaluator outputs and profile hashes match the board artifact hashes.

**Step 4: Assemble mandatory materials**

Use `tools.build_submission_bundle` with the filled registration form, updated report, PPT, execution guide, data-use description, board demo video, three predictions, and FPS evidence.

**Step 5: Final verification**

Run: `& ".\.venv\Scripts\python.exe" -m pytest -q` and final bundle validation before delivery.
