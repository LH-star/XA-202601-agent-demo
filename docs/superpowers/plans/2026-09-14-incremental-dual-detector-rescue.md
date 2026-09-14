# Incremental Dual-Detector Rescue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fixed class-partition detector that preserves old classes 0-3 with the verified base OM while accepting new classes 4-5 from the existing incremental candidate, then expose and validate it as the post-increment board path without changing the current fallback path.

**Architecture:** The new detector is a composition around two existing lazy Ascend YOLO detectors. It runs both on the same frame, filters each result to its declared class partition, applies the existing deterministic class-aware NMS, and emits one `DetectionResult` with a composite identity. A v4 acceptance profile and explicit CLI bindings make the seven OM files auditable; the existing v3 profile and `run_fallback.sh` remain backward compatible.

**Tech Stack:** Python 3.10, dataclasses, NumPy, PyYAML, pytest, Ascend ACL/OM runtime, deterministic ZIP packaging.

---

### Task 1: Add the class-partition detector with unit coverage

**Files:**
- Create: `deployment/ascend/partition_detector.py`
- Test: `tests/test_partition_detector.py`

- [x] **Step 1: Write failing tests for partitioning, ordering, NMS, identity mismatch, failure propagation, and idempotent close.**

Use fake detectors implementing `detector_id`, `detect`, and `close`; construct real `ImageInput` and `DetectionRequest` values; assert labels 0-3 are accepted only from the old child, labels 4-5 only from the new child, warnings contain `class_partition_fusion`, composite model identity includes both versions, mismatched frame/trace/coordinate metadata raises `RecoverableModelError`, child exceptions are propagated, and `close()` calls each child once.

- [x] **Step 2: Run the focused test and confirm it fails because the module does not exist.**

Run: `python -m pytest -q tests/test_partition_detector.py`

Expected: collection failure for the missing `deployment.ascend.partition_detector` module.

- [x] **Step 3: Implement `ClassPartitionDetector`.**

The constructor validates non-empty detector id, distinct old/new children, old labels `[0, 1, 2, 3]`, new labels `[4, 5]`, and stores `nms_threshold`. `detect()` runs both children on the unchanged request, validates frame id, trace id, and `xyxy_pixels`, filters labels by partition, concatenates boxes/scores/labels, calls `detection.onnx_backend._class_aware_nms`, and returns a `DetectionResult` sorted by descending score and original stable index. Its model version is `class_partition_v1:{old_version}+{new_version}`, inference time includes both child calls and fusion, and warnings are the stable tuple `("class_partition_fusion",)` plus `partition_out_of_range` when a child emitted an out-of-partition label. Any child failure is allowed to escape without returning partial results. `close()` is idempotent and closes old then new exactly once.

- [x] **Step 4: Run the focused test and the detector contract tests.**

Run: `python -m pytest -q tests/test_partition_detector.py tests/test_detection_contracts.py`

Expected: all selected tests pass.

- [x] **Step 5: Commit the detector and tests.**

Run:
```powershell
git add deployment/ascend/partition_detector.py tests/test_partition_detector.py
git commit -m "feat: add class partition detector fusion"
```

### Task 2: Assemble fused Ascend pipelines and expose explicit CLI bindings

**Files:**
- Modify: `pipeline/ascend_formal.py`
- Modify: `tools/_ascend_submission.py`
- Test: `tests/test_ascend_submission_cli.py`

- [x] **Step 1: Add failing tests for old-detector arguments and legacy behavior.**

Assert the parser accepts `--det-ir-old-model`, `--det-sar-old-model`, `--det-ir-old-version`, and `--det-sar-old-version`; assert `ascend_pipeline_kwargs()` includes the old bindings only when supplied; assert a direct non-fused invocation still produces the existing five model bindings and does not set fusion arguments.

- [x] **Step 2: Run the focused CLI test and confirm the new options fail.**

Run: `python -m pytest -q tests/test_ascend_submission_cli.py`

Expected: argument parsing or expected kwargs assertions fail for the new options.

- [x] **Step 3: Add explicit old-detector arguments and preserve direct defaults.**

Add optional path/version parser arguments. Include them in `_profile_runtime()` only when both old paths are present. In `ascend_pipeline_kwargs()`, pass `old_det_ir_model`, `old_det_sar_model`, `old_det_ir_version`, and `old_det_sar_version` only for fused runs; reject a half-specified pair with `ConfigError`.

- [x] **Step 4: Add fused assembly to `build_ascend_pipeline()`.**

Add optional old model paths and versions. Validate both paths together. For each sensor, create the current incremental lazy detector as the new child and a second lazy detector with class count 4 as the old child, then wrap both in `ClassPartitionDetector`. Keep the old five-model assembly unchanged when old paths are absent. Add all newly created children and wrappers to `closeables`, and keep the existing shared `AscendRuntime` and route warmup behavior.

- [x] **Step 5: Run focused tests and existing assembly tests.**

Run: `python -m pytest -q tests/test_ascend_submission_cli.py tests/test_ascend_formal.py tests/test_pipeline_factory.py`

Expected: all selected tests pass and legacy assembly tests remain green.

- [x] **Step 6: Commit the assembly and CLI changes.**

Run:
```powershell
git add pipeline/ascend_formal.py tools/_ascend_submission.py tests/test_ascend_submission_cli.py
git commit -m "feat: expose fused old and new detector bindings"
```

### Task 3: Add the immutable v4 acceptance profile and validation tests

**Files:**
- Create: `configs/competition_acceptance_v4.yaml`
- Modify: `deployment/acceptance.py`
- Test: `tests/test_competition_acceptance.py`

- [x] **Step 1: Write failing tests for the v4 profile and seven-model runtime identity.**

Test that v4 loads with `fusion.mode=class_partition_v1`, old/new class partitions, and base-state provenance; fused incremental runtime accepts exactly `sensor`, `scene`, `decision`, `det_ir_old`, `det_sar_old`, `det_ir`, and `det_sar`; missing, swapped, mutated, or wrong-version old bindings are rejected; legacy v3 still accepts exactly five bindings.

- [x] **Step 2: Run the focused acceptance tests and confirm failure.**

Run: `python -m pytest -q tests/test_competition_acceptance.py -k 'fusion or v4 or seven'`

Expected: failures because v4 is absent and the validator only knows the legacy five-key runtime.

- [x] **Step 3: Add `competition_acceptance_v4.yaml` with frozen identities.**

Declare the existing shared sensor/scene/decision hashes, base IR/SAR hashes, score-sprint incremental IR/SAR hashes, raw IR/SAR preprocessing, class count 6 for the incremental state, `class_partition_v1`, old classes `[0,1,2,3]`, new classes `[4,5]`, and `old_state: base`. Define official submission roles for base model/base test, fused incremental/base test, and fused incremental/incremental test.

- [x] **Step 4: Extend acceptance parsing and runtime validation conditionally.**

Validate optional fusion metadata only when present, require exactly the declared old/new partitions, and derive old detector expected specs from `states.base.detectors`. For fused incremental state require the seven model keys and include all seven identities in the acceptance manifest. Keep the existing five-key path and error semantics for v1-v3 profiles.

- [x] **Step 5: Make CLI profile defaults resolve the seven identities.**

When the selected state declares fusion, default the old detector versions from the base state and require the explicit old paths. Build the runtime model map with the seven names so profile hash and SHA checks occur before OM loading.

- [x] **Step 6: Run acceptance tests and commit.**

Run: `python -m pytest -q tests/test_competition_acceptance.py tests/test_ascend_submission_cli.py`

Expected: all selected tests pass.

Commit:
```powershell
git add configs/competition_acceptance_v4.yaml deployment/acceptance.py tools/_ascend_submission.py tests/test_competition_acceptance.py
git commit -m "feat: add auditable fused acceptance profile"
```

### Task 4: Add the board rescue runner and package entries

**Files:**
- Create: `deployment/run_fused_fallback.sh`
- Modify: `tools/package_ascend_deployment.py`
- Test: `tests/test_deployment_package.py`

- [x] **Step 1: Write a packaging test for the new runtime files and no model bytes.**

Build a temporary package from the repository, assert the archive contains `runtime_code/deployment/ascend/partition_detector.py`, `runtime_code/deployment/run_fused_fallback.sh`, and `runtime_code/configs/competition_acceptance_v4.yaml`, and assert no `.om`, `.onnx`, `.pt`, or `.pth` entries exist.

- [x] **Step 2: Implement `run_fused_fallback.sh`.**

Accept the same four arguments as `run_fallback.sh`. For the base role use state `base` and the existing detector names. For the two incremental roles use state `incremental_candidate`, the seven-model v4 bindings, and candidate names. Resolve output namespace from v4, reject an existing output directory, source CANN and the configured venv, set `PYTHONPATH`, and invoke `tools.run_ascend_submission` with `--acceptance-profile competition_acceptance_v4.yaml`, `--warmup-routes`, and the same frozen thresholds. Never overwrite the old runner or recovered archive.

- [x] **Step 3: Register all new files in the deterministic package list.**

Add v4 config, partition detector, and fused runner to `_RUNTIME_FILES`; retain all existing entries.

- [x] **Step 4: Run packaging and shell syntax tests.**

Run:
```powershell
python -m pytest -q tests/test_deployment_package.py
bash -n deployment/run_fused_fallback.sh
```

Expected: package test passes and shell syntax exits 0.

- [x] **Step 5: Commit the runner and package changes.**

Run:
```powershell
git add deployment/run_fused_fallback.sh tools/package_ascend_deployment.py tests/test_deployment_package.py configs/competition_acceptance_v4.yaml deployment/ascend/partition_detector.py
git commit -m "feat: add board fused rescue runner"
```

### Task 5: Full verification and board handoff artifact

**Files:**
- Modify: `docs/competition_status.md` or the current status document selected by the repository’s existing convention.
- Create: `docs/superpowers/reports/2026-09-14-incremental-dual-detector-rescue.md`

- [x] **Step 1: Run the focused regression suite.**

Run:
```powershell
python -m pytest -q tests/test_partition_detector.py tests/test_ascend_submission_cli.py tests/test_competition_acceptance.py tests/test_deployment_package.py
```

- [ ] **Step 2: Run the complete repository test suite.**

Run: `python -m pytest -q`

Expected: no new failures; the existing dataset-junction-dependent tests must pass when the local `artifacts/yolo_dataset` junction is present.

- [x] **Step 3: Build the runtime package and verify manifest hashes.**

Run:
```powershell
python -m tools.package_ascend_deployment --output artifacts/deployment/ascend310b4/fused_rescue
python -m zipfile -t artifacts/deployment/ascend310b4/fused_rescue/ascend310b4-formal-pipeline-runtime.zip
```

- [x] **Step 4: Document board execution and rollback.**

Record the v4 profile, seven OM bindings, exact output roles, acceptance gates, and the rule that official metrics remain pending until the organizer evaluator is run. State that the current board archive remains the immutable rollback package.

- [ ] **Step 5: Commit the verification report and status update.**

Run:
```powershell
git add docs/competition_status.md docs/superpowers/reports/2026-09-14-incremental-dual-detector-rescue.md
git commit -m "docs: record fused rescue validation and handoff"
```
