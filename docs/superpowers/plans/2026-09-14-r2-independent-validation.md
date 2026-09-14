# R2 Independent Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the formal incremental trainer's train-equals-validation data view with a deterministic, disjoint, stratified R2 holdout and carry its identity into candidate metadata.

**Architecture:** Extend `incremental.data_config.build_proxy_data_yaml` with an opt-in validation policy used by the two official configs. Materialization owns deterministic selection and separate train/val trees; formal preflight freezes the policy, and metadata copies the resolved hashes and counts from the generated data YAML.

**Tech Stack:** Python 3.10+, pathlib, hashlib, csv, PyYAML, pytest, Ultralytics data YAML.

---

### Task 1: Specify the disjoint stratified materialization contract

**Files:**
- Modify: `tests/test_incremental_data_config.py`
- Modify: `incremental/data_config.py`

- [x] **Step 1: Write failing tests**

Add fixtures with at least five samples in each `(sensor, scene, class_ids)` stratum. Assert that `validation_fraction=0.2` and `validation_seed=20260705` produce distinct train/val lists, identical output across two fresh directories, complete class coverage, separate image/label trees, and hashes recorded in the YAML. Add a one-sample stratum test expecting `ValueError`.

- [x] **Step 2: Verify RED**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_incremental_data_config.py
```

Expected: new tests fail because `build_proxy_data_yaml` does not accept validation arguments and still aliases `val` to `train_list.txt`.

- [x] **Step 3: Implement the split**

Add a small immutable sample record carrying paths, sensor, scene, class IDs, and stem. Implement stable SHA256 ordering per stratum, allocate `round(count * fraction)` validation samples clamped to `1..count-1`, and validate disjointness and class coverage. Materialize each sample into its selected split directory and write independent list files.

- [x] **Step 4: Verify GREEN**

Run the Task 1 command. Expected: all tests pass.

### Task 2: Freeze the policy in formal configs and preflight

**Files:**
- Modify: `incremental/configs/official_round_1_ir.yaml`
- Modify: `incremental/configs/official_round_1_sar.yaml`
- Modify: `incremental/train_incremental.py`
- Modify: `tests/test_official_incremental_preflight.py`

- [x] **Step 1: Write failing tests**

Require both official configs to contain exactly:

```python
{"strategy": "stratified_holdout_v1", "fraction": 0.2, "seed": 20260705}
```

Add preflight rejection cases for missing policy, changed fraction, changed seed, and unknown strategy.

- [x] **Step 2: Verify RED**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_official_incremental_preflight.py
```

Expected: failures show that formal configs and preflight do not yet enforce the policy.

- [x] **Step 3: Implement config enforcement and propagation**

Add the validation block to both configs. In preflight compare the exact mapping. In `_train_with_ultralytics`, pass its fraction and seed to `build_proxy_data_yaml`, print both counts, and fail if either side is empty.

- [x] **Step 4: Verify GREEN**

Run the Task 2 command. Expected: all tests pass.

### Task 3: Bind resolved split evidence to training metadata

**Files:**
- Modify: `incremental/train_incremental.py`
- Modify: `tests/test_official_incremental_preflight.py`

- [x] **Step 1: Write a failing metadata test**

Create an `incremental_data.yaml` beside a test checkpoint containing a `validation_split` mapping. Call `_save_metadata` and assert the same strict mapping appears under `validation_split` in `training_metadata.json`. Add malformed/missing evidence rejection for an official candidate.

- [x] **Step 2: Verify RED**

Run the single metadata test. Expected: failure because metadata currently ignores the generated data YAML.

- [x] **Step 3: Implement metadata propagation**

Load the generated YAML only for formal official candidates, require strategy, fraction, seed, counts, class coverage and 64-character list hashes, then copy the mapping into metadata. Proxy and synthetic paths remain backward compatible.

- [x] **Step 4: Verify GREEN**

Run both targeted test files. Expected: all tests pass.

### Task 4: Update the GPU handoff procedure and verify the branch

**Files:**
- Modify: `docs/GPU_INCREMENTAL_SCORE_SPRINT.md`
- Modify locally (ignored): `artifacts/private_guides/GPU_PR91_RETENTION_SHORT_RUNBOOK.md`
- Test: `tests/test_collaboration_docs.py`

- [x] **Step 1: Update instructions**

State that the previous five-epoch return proved the PR91 loss path only. Replace the next-run instructions with a fresh output root using the new independent split, retain the two optimized base checkpoints, run IR/SAR sequentially, and require validation evidence in metadata before packing.

- [x] **Step 2: Run focused verification**

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_incremental_data_config.py tests/test_official_incremental_preflight.py tests/test_incremental_formal_training.py tests/test_gpu_handoff.py tests/test_collaboration_docs.py
```

Expected: all pass.

- [x] **Step 3: Run diff and repository checks**

```powershell
git diff --check
git status --short
```

Expected: no whitespace errors and only intended files changed.
