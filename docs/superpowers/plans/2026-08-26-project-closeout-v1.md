# XA-202601 Project Closeout v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish every repository-level deliverable that does not require the official incremental test set, a real Ascend 310B environment, or the final competition submission archive.

**Architecture:** Add one read-only readiness CLI that treats tracked configs and metric evidence as the source of truth, reports local private-artifact availability separately, and explicitly allowlists the three external blockers. Reuse the existing scene-description, quality-estimation, incremental-selection, formal Pipeline, and model evidence implementations; close gaps by tests and status synchronization rather than parallel abstractions.

**Tech Stack:** Python 3.11, dataclasses/dicts, `argparse`, JSON with `allow_nan=False`, pytest, Markdown consistency tests, GitHub CLI.

---

### Task 1: Define repository readiness behavior with failing tests

**Files:**
- Create: `tests/test_project_readiness.py`
- Modify: `tests/test_tool_entrypoints.py`

- [ ] **Step 1: Add a happy-path test for tracked evidence**

Create a test that calls the intended API:

```python
from tools.check_project_readiness import build_readiness_report


def test_repository_is_ready_except_for_the_three_external_blockers(repository_root):
    report = build_readiness_report(repository_root)
    assert report["status"] == "ready_except_external_blockers"
    assert all(gate["status"] == "passed" for gate in report["internal_gates"])
    assert [item["blocker_id"] for item in report["external_blockers"]] == [
        "official_incremental_evaluation",
        "ascend_310b_validation",
        "competition_submission_bundle",
    ]
```

- [ ] **Step 2: Add failure-path tests**

Copy the minimum evidence tree into `tmp_path`, remove or mutate one required metric, and assert:

```python
report = build_readiness_report(tmp_path)
assert report["status"] == "internal_gates_failed"
assert any(gate["status"] == "failed" for gate in report["internal_gates"])
```

Also test invalid JSON and a non-finite numeric value are rejected rather than serialized.

- [ ] **Step 3: Add local private-artifact tests**

Create a temporary registry and artifact root with one matching SHA256 and one missing artifact. Assert that `local_prerequisites` reports each resource independently and does not change the repository-level status.

- [ ] **Step 4: Register the new tool entrypoint**

Add `check_project_readiness` to the module list in `tests/test_tool_entrypoints.py` and assert `python -m tools.check_project_readiness --help` is import-safe.

- [ ] **Step 5: Run tests and observe RED**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_project_readiness.py tests/test_tool_entrypoints.py -p no:cacheprovider
```

Expected: failure because `tools.check_project_readiness` does not exist.

### Task 2: Implement the read-only readiness checker

**Files:**
- Create: `tools/check_project_readiness.py`
- Modify: `tools/README.md`

- [ ] **Step 1: Implement evidence loading and finite-value validation**

Use `json.loads`, recursively reject non-finite floats, and return a failed gate for missing/invalid evidence. Do not silently substitute defaults.

- [ ] **Step 2: Implement exact internal gates**

Validate these repository truths:

```python
REQUIRED_GATES = {
    "contracts_v1": ("common/contracts_v1.py", "schemas/pipeline_result.schema.json"),
    "canonical_data": ("docs/base_split_manifest.csv", "configs/data_split_v1.yaml"),
    "scene_v1": ("docs/metrics/scene_v1.json", "formal_local_cpu_validated"),
    "det_ir_v1": ("docs/metrics/det_ir_v1.json", "formal_local_cpu_validated"),
    "det_sar_v1": ("docs/metrics/det_sar_v1.json", "formal_local_cpu_validated"),
    "decision_v2_review": ("docs/metrics/decision_v2_gpu_handoff.json", "candidate_not_promoted"),
    "formal_onnx_pipeline": ("docs/metrics/pipeline_onnx_v1_smoke.json", "formal_local_cpu_onnx_smoke_passed"),
    "deployment_preflight": ("docs/metrics/deployment_preflight_v1.json", "formal_cpu_onnx_and_atc_preflight_passed"),
    "incremental_retrain_gate": ("docs/metrics/incremental_round_1_gpu_handoff.json", "awaiting_official_evaluation"),
}
```

For the decision gate also require `promotion.promoted is False`; for incremental require `retrained_candidate.saturation_gate.status == "passed"`, zero saturated images, and no registry/Pipeline mutation; for deployment require `atc.executed is False` so CPU preflight cannot be mistaken for hardware completion.

- [ ] **Step 3: Implement local resource inspection**

When `artifact_root` is supplied, load `configs/model_registry.yaml`, resolve each non-reference model resource under that root, and report `present`, `missing`, or `sha256_mismatch`. When omitted, report `checked: false` without failing repository readiness.

- [ ] **Step 4: Implement CLI and strict JSON output**

Support:

```text
--repo-root PATH
--artifact-root PATH
--output PATH
```

Print with `json.dumps(..., ensure_ascii=False, allow_nan=False, indent=2)`. Return `0` only when internal gates pass; return `2` for internal failures or invalid inputs. Output files must be written under the caller-selected location only.

- [ ] **Step 5: Run focused tests and observe GREEN**

Run the Task 1 command. Expected: all focused tests pass.

### Task 3: Freeze scene/quality/incremental boundaries and backlog truth

**Files:**
- Modify: `tests/test_collaboration_docs.py`
- Modify: `README.md`
- Modify: `docs/issue_backlog.md`
- Modify: `pipeline/README.md`
- Modify: `scene_understanding/README.md`
- Modify: `decision/README.md`
- Modify: `incremental/README.md`
- Modify: `deployment/README.md`

- [ ] **Step 1: Add failing documentation consistency tests**

Require the root README to contain the readiness command and exactly the three external blocker IDs. Require backlog rows to stop claiming these already-landed tasks are open or awaiting PR: `W2-S1-02`, `W2-S2-02`, `W2-S3-01`, `W2-S6-01`, `W3-S1-01`, `W3-S3-01`, `W3-S3-03`, and the implementation portion of `W3-S5-01`.

- [ ] **Step 2: Verify RED**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_collaboration_docs.py -p no:cacheprovider
```

Expected: failure on stale status wording and missing readiness command.

- [ ] **Step 3: Update existing documentation only**

Document these exact boundaries:

- scene description is canonical, weather is `unknown`, and no filename label is consumed;
- `BasicQualityEstimator` is the accepted deterministic quality feature extractor, not a supervised weather model;
- `IncrementalBuffer` is the accepted online metadata-only selector, not replay or offline training;
- Decision v2 experiment is complete with a non-promotion result; rule strategy remains the frozen baseline;
- official incremental metrics and Ascend results remain external blockers.

Do not add another README or duplicate task ledger.

- [ ] **Step 4: Run documentation tests and observe GREEN**

Run the Step 2 command. Expected: all tests pass.

### Task 4: Update existing technical reports and commit a portable readiness snapshot

**Files:**
- Modify: `docs/data_engineering_report.md`
- Create: `docs/metrics/project_readiness_v1.json`
- Modify: `tests/test_project_readiness.py`
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Add failing snapshot/report tests**

Assert the committed snapshot equals `build_readiness_report(repository_root)` after removing only machine-local prerequisite details. Assert the data report includes canonical sensor views, R2 Round 1 counts, and the explicit decision to close enhancement exploration without replacing raw.

- [ ] **Step 2: Verify RED**

Run the two focused test modules and confirm the snapshot/report assertions fail.

- [ ] **Step 3: Generate the snapshot through production code**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" `
  -m tools.check_project_readiness `
  --repo-root . `
  --output docs/metrics/project_readiness_v1.json
```

The tracked snapshot must contain `local_prerequisites.checked=false`; machine-specific resource checks go to ignored `artifacts/project_readiness.json`.

- [ ] **Step 4: Update the existing data report**

Record `base_split_v1`, IR `380/77/83`, SAR `160/27/23`, R2 IR `100`, R2 SAR `40`, no fatal base-data exclusions, raw as default, and denoise modes as optional closed candidates rather than unfinished blockers.

- [ ] **Step 5: Run focused tests and observe GREEN**

Run the Task 4 focused modules. Expected: all pass.

### Task 5: Verify runnable closeout behavior

**Files:**
- Verify: `tools/check_project_readiness.py`
- Verify: documentation and tests changed in Tasks 1-4

- [ ] **Step 1: Run repository-only readiness**

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" `
  -m tools.check_project_readiness --repo-root .
```

Expected: exit `0`, `status=ready_except_external_blockers`, nine internal gates passed, exactly three external blockers.

- [ ] **Step 2: Run local prerequisite readiness**

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" `
  -m tools.check_project_readiness `
  --repo-root . `
  --artifact-root "D:\Documents\LH\PyTorch\plan"
```

Expected: resource presence/hash is reported without changing repository-level status.

- [ ] **Step 3: Run focused and full tests**

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_project_readiness.py tests/test_collaboration_docs.py tests/test_scene_description.py `
  tests/test_formal_pipeline.py -p no:cacheprovider

& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
```

- [ ] **Step 4: Audit the diff**

Run `git diff --check`, `git status --short`, and inspect every changed path. Confirm no private artifact, ZIP, weight, dataset, cache, or device log is staged.

### Task 6: Submit the closeout PR and retire stale GitHub work

**Files:**
- No repository files beyond Tasks 1-5.

- [ ] **Step 1: Commit implementation**

Stage only the planned source, tests, existing docs, and readiness snapshot. Commit with:

```text
feat: add project closeout readiness
```

- [ ] **Step 2: Push and create a PR to `develop`**

PR summary must state the three exclusions and include focused/full pytest results. Do not merge automatically.

- [ ] **Step 3: Review stale PRs before closing**

Compare PR #25, #27, and #40 against `develop`. Close only when all useful behavior is already present; comment with the superseding metrics/config/tests. Never merge obsolete branches merely to clear the list.

- [ ] **Step 4: Close completed Issues**

Close #17 and #18 with links to `docs/metrics/det_ir_v1.json`, `docs/metrics/det_sar_v1.json`, ONNX/formal Pipeline evidence, and the new closeout PR. Keep #19 open as the project overview.

- [ ] **Step 5: Report remaining work**

The final report must list only:

1. official incremental evaluation;
2. Ascend 310B validation;
3. final competition submission bundle.
