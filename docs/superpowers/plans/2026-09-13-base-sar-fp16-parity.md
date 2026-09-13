# Base SAR FP16 Semantic Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` or `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Accept Ascend FP16 detector output only when the normal semantic IoU rule passes or every matched box differs by no more than 0.25 original-image pixels, then bind verified four-class base OM hashes to the KRR acceptance profile.

**Architecture:** Keep the existing class-count, label, detection-count, score-delta, and 0.95-IoU checks. Add a narrowly scoped coordinate-delta fallback for stable static-OM FP16 rounding; the report will expose per-match coordinate deltas and the rule used. The acceptance profile records only hashes measured on the 310B4 board.

**Tech Stack:** Python 3.11, NumPy, pytest, YAML.

---

### Task 1: Define and verify the FP16 coordinate fallback

**Files:**
- Modify: `deployment/ascend/parity.py`
- Modify: `tests/test_ascend_parity.py`

- [x] **Step 1: Write failing tests**

Add one small-box test whose decoded coordinates drift by at most `0.25` pixels and has IoU below `0.95`; expect `status == "pass"` and `match["accepted_by"] == "coordinate_tolerance"`. Add one otherwise identical test with a `0.26`-pixel edge difference; expect `status == "fail"`.

- [x] **Step 2: Run the focused test file and verify RED**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_ascend_parity.py
```

Expected: the new assertions fail because no coordinate tolerance exists.

- [x] **Step 3: Implement the minimal parity evidence**

Compute `max_coordinate_delta_px = max(abs(actual_box - expected_box))` for every matched pair. Pass a pair when its score delta is within `0.01` and either its IoU is at least `0.95` or its coordinate delta is at most `0.25`. Preserve failure for missing/mismatched labels and detection counts. Record `accepted_by` as `iou` or `coordinate_tolerance` and add `max_coordinate_delta_px` to each match and the report criteria.

- [x] **Step 4: Verify GREEN**

Run the focused parity and acceptance tests:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_ascend_parity.py tests/test_competition_acceptance.py
```

Expected: all tests pass.

### Task 2: Bind verified base OM identities

**Files:**
- Modify: `configs/competition_acceptance_v3.yaml`
- Modify: `tests/test_competition_acceptance.py`
- Modify: `deployment/README.md`

- [x] **Step 1: Write a failing profile assertion**

Assert the current v3 base state contains the measured Ascend OM hashes:

```python
assert profile.states["base"]["detectors"]["IR"]["sha256"] == "552c1d5c13986d2d77fa494c2f8b545d9d39b3f15b78c3ac75ab20eed08ce18a"
assert profile.states["base"]["detectors"]["SAR"]["sha256"] == "444be179ce0fb636aabce19a8369d3b5e4287c1f296d9e21bd7dcb60b880c0be"
```

- [x] **Step 2: Run the focused profile test and verify RED**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_competition_acceptance.py
```

Expected: it fails because v3 has only base versions, not OM hashes.

- [x] **Step 3: Record only measured board identity and status**

Change the v3 base detectors to mappings with their version and the two measured OM hashes. Correct the deployment status text: both base models have board conversion and semantic parity evidence, while official KRR remains pending official test data and evaluator results.

- [x] **Step 4: Verify and commit**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_ascend_parity.py tests/test_competition_acceptance.py
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q
git diff --check
```

Commit:

```powershell
git add deployment/ascend/parity.py tests/test_ascend_parity.py configs/competition_acceptance_v3.yaml tests/test_competition_acceptance.py deployment/README.md docs/superpowers/plans/2026-09-13-base-sar-fp16-parity.md
git commit -m "fix: accept bounded Ascend FP16 detector drift"
```
