# Current Submission Bundle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a current XA-202601 competition-candidate ZIP that contains runnable local CPU artifacts while explicitly excluding videos, full restricted datasets and unverified hardware claims.

**Architecture:** Add one standard-library packaging CLI that exports tracked source from the current Git checkout, copies only registry-verified formal artifacts and the retrained incremental candidate, adds two unlabeled smoke inputs, produces a manifest and SHA256 list, then validates a fresh extraction. The package is generated under ignored `artifacts/submission/`, so repository source and local data are not overwritten.

**Tech Stack:** Python 3.11, pathlib, hashlib, json, zipfile, subprocess, PyYAML, pytest.

---

### Task 1: Define bundle file policy with failing tests

**Files:**
- Create: `tests/test_submission_bundle.py`
- Create: `tools/build_submission_bundle.py`

- [ ] **Step 1: Write fixture-driven tests**

Create a tiny temporary repository with a tracked source file, registry-owned formal model files, retrained incremental payload files and two input images. Assert `build_bundle()` creates exactly one top-level directory and includes:

```text
README.md
configs/model_registry.yaml
artifacts/models/scene/scene_v1/model.pth
candidates/incremental_round_1/payload/ir/candidate_round_1.pt
examples/inputs/ir_smoke.png
PACKAGE_MANIFEST.json
SHA256SUMS.txt
参赛包说明.md
```

Assert it excludes `.git/`, `.venv/`, `artifacts/yolo_dataset/`, `runs/`, `*.mp4`, `*.om` and an initial rejected candidate file.

- [ ] **Step 2: Run the focused test before implementation**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_submission_bundle.py -p no:cacheprovider
```

Expected: fail because `tools.build_submission_bundle` does not exist.

### Task 2: Implement deterministic staging and ZIP construction

**Files:**
- Create: `tools/build_submission_bundle.py`
- Test: `tests/test_submission_bundle.py`

- [ ] **Step 1: Export tracked source files**

Implement `collect_tracked_files(repo_root)` using `git ls-files -z`. Copy only returned regular files into staging, excluding any path beginning with `.git/`, `.venv/`, `artifacts/`, `runs/`, `.worktrees/` or cache directories.

- [ ] **Step 2: Verify and copy formal registry artifacts**

Implement `copy_formal_artifacts(repo_root, artifact_root, staging_root)`. Read `configs/model_registry.yaml`, require exactly these IDs and verify each SHA256 before copying it with its registry-relative path:

```text
scene_v1
scene_v1_onnx
decision_v1
decision_v1_onnx
det_ir_v1
det_ir_v1_onnx
det_sar_v1
det_sar_v1_onnx
```

- [ ] **Step 3: Copy only the retrained incremental candidate**

Read `docs/metrics/incremental_round_1_gpu_handoff.json`, require `retrained_candidate.saturation_gate.status == "passed"` and `promotion.promoted == false`, then copy the named imported handoff manifest, verification report and `payload/ir` and `payload/sar` directories to `candidates/incremental_round_1/`.

- [ ] **Step 4: Add smoke inputs and package metadata**

Copy one deterministic IR and one SAR PNG from `artifacts/yolo_dataset/images/test/` to `examples/inputs/`. Generate `参赛包说明.md`, `PACKAGE_MANIFEST.json` and `SHA256SUMS.txt` with external blockers and exact no-video status.

- [ ] **Step 5: Create ZIP and sidecar hash**

Zip the staging top-level directory as `XA-202601_submission_bundle_YYYYMMDD.zip`, create a same-directory `.sha256.txt`, and return a structured result containing package path, SHA256, file count and staging manifest.

- [ ] **Step 6: Run focused tests**

Run the Task 1 test command. Expected: all bundle policy tests pass.

### Task 3: Verify a fresh extraction is runnable

**Files:**
- Modify: `tools/build_submission_bundle.py`
- Test: `tests/test_submission_bundle.py`

- [ ] **Step 1: Add extraction validation**

Implement `validate_bundle()` to extract ZIP to a temporary directory, validate the top-level directory, verify every SHA256 entry and reject banned paths/extensions. It must verify that the package manifest says `video_included=false`, `official_incremental_metrics="not_measured"` and `ascend_310b_validation="pending"`.

- [ ] **Step 2: Run package-local readiness and smoke commands**

When `--verify-runtime` is supplied, run from the extracted package:

```powershell
python -m tools.check_project_readiness --repo-root . --artifact-root .
python -m tools.run_formal_pipeline --image examples/inputs/ir_smoke.png --sensor IR --runtime onnx
python -m tools.run_formal_pipeline --image examples/inputs/sar_smoke.png --sensor SAR --runtime onnx
```

Require `ready_except_external_blockers`, 8 formal resources present and `fallback_used=false` for both smoke outputs.

- [ ] **Step 3: Extend tests for tampering**

Create a ZIP, mutate one extracted payload file and assert `validate_bundle()` raises a checksum error. Confirm the normal ZIP passes validation.

- [ ] **Step 4: Run focused tests**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_submission_bundle.py -p no:cacheprovider
```

Expected: all package creation, exclusion and tamper tests pass.

### Task 4: Build the current package and run final verification

**Files:**
- Create: `artifacts/submission/XA-202601_submission_bundle_20260827.zip`
- Create: `artifacts/submission/XA-202601_submission_bundle_20260827.zip.sha256.txt`
- Create: `artifacts/submission/XA-202601_submission_bundle_20260827.manifest.json`
- Verify: `tools/build_submission_bundle.py`
- Verify: `tests/test_submission_bundle.py`

- [ ] **Step 1: Build with real artifacts**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m tools.build_submission_bundle `
  --repo-root . `
  --artifact-root "D:\Documents\LH\PyTorch\plan" `
  --output-dir "D:\Documents\LH\PyTorch\plan\artifacts\submission" `
  --build-date 20260827 `
  --verify-runtime
```

Expected: bundle validates, all 8 formal artifacts are present and both IR/SAR CPU ONNX smokes use no fallback.

- [ ] **Step 2: Inspect the ZIP inventory**

Verify source, report, metrics, formal artifacts, retrained candidate, two smoke images, manifest and SHA256 list are present. Verify no `.mp4`, `.avi`, `.om`, raw dataset directory, `.git`, `.venv`, `runs/` or initial rejected candidate is present.

- [ ] **Step 3: Run complete regression tests**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
```

Expected: all existing tests plus bundle tests pass.

- [ ] **Step 4: Commit only reusable source changes**

```powershell
git add tools/build_submission_bundle.py tests/test_submission_bundle.py `
  docs/superpowers/specs/2026-08-27-current-submission-bundle-design.md `
  docs/superpowers/plans/2026-08-27-current-submission-bundle.md
git commit -m "feat: add verified current submission bundle"
```

Do not add ignored ZIP, model weights, extracted staging data or runtime outputs to Git.
