# Incremental Candidate Real-Image Reference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce auditable PyTorch/ONNX reference tensors for each six-class Round 1 detector candidate from real R2 images.

**Architecture:** Add one narrowly scoped CLI in `tools/` that delegates image tensor creation to the existing detector preprocessing function. The tool writes candidate-local arrays and JSON metadata, validates PyTorch against ONNX Runtime, and leaves packaging and board conversion to existing tools.

**Tech Stack:** Python 3.11, NumPy, Pillow, PyTorch, Ultralytics, ONNX Runtime, pytest.

---

### Task 1: Define the real-image reference API with tests

**Files:**
- Create: `tools/build_incremental_candidate_reference.py`
- Create: `tests/test_incremental_candidate_reference.py`

- [x] **Step 1: Write failing tests**

```python
def test_build_reference_uses_canonical_image_preprocessing(tmp_path: Path) -> None:
    result = build_candidate_reference(...)
    assert np.array_equal(np.load(result.input_path), letterbox_bgr_to_rgb_chw_float32(source_pixels, 640))
    assert result.metadata["source_image_sha256"] == sha256(source_image)

def test_build_reference_rejects_sensor_filename_mismatch(tmp_path: Path) -> None:
    with pytest.raises(CandidateReferenceError, match="does not match sensor"):
        build_candidate_reference(sensor_type="IR", image_path=sar_image, ...)
```

- [x] **Step 2: Run tests and confirm they fail because the module is missing**

Run: `& "..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_incremental_candidate_reference.py`

- [x] **Step 3: Implement the minimal builder and CLI**

Expose `build_candidate_reference(...)` and a `python -m tools.build_incremental_candidate_reference` entry point. Validate explicit inputs, use `letterbox_bgr_to_rgb_chw_float32`, run checkpoint and ONNX inference, write `reference_input.npy`, `reference_output.npy`, and `reference_metadata.json`, then atomically add `reference_source` to the adjacent `model_spec.yaml` after all checks pass.

- [x] **Step 4: Re-run the unit tests**

Run: `& "..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_incremental_candidate_reference.py`

Expected: all tests pass.

### Task 2: Preserve package and documentation boundaries

**Files:**
- Modify: `deployment/README.md`
- Modify: `tests/test_collaboration_docs.py`

- [x] **Step 1: Write a failing documentation assertion**

```python
assert "build_incremental_candidate_reference" in deployment_readme
assert "random" in deployment_readme
```

- [x] **Step 2: Run the focused assertion and confirm it fails**

Run: `& "..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_collaboration_docs.py -k incremental`

- [x] **Step 3: Document the exact local command and promotion boundary**

State that a R2 IR image and R2 SAR image must create the fixed references before packaging, and that `--class-count 6` is board validation only, not promotion.

- [x] **Step 4: Re-run focused documentation tests**

Run: `& "..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_collaboration_docs.py -k incremental`

Expected: all selected tests pass.

### Task 3: Generate local candidate artifacts and verify integration

**Files:**
- Generated only: `artifacts/models/incremental/round_1/{ir,sar}/reference_*.npy`
- Generated only: `artifacts/models/incremental/round_1/{ir,sar}/reference_metadata.json`
- Generated only: `artifacts/deployment/ascend310b4/incremental_round_1_candidate_v2/`
- Create: `tools/package_incremental_candidate_deployment.py`
- Create: `tests/test_incremental_candidate_deployment_package.py`

- [x] **Step 1: Run the new CLI for an explicit R2 IR image and SAR image**

```powershell
& ".\\.venv\\Scripts\\python.exe" -m tools.build_incremental_candidate_reference ...
```

- [x] **Step 2: Inspect metadata and assert source image hashes are present**

Run: `Get-Content artifacts/models/incremental/round_1/ir/reference_metadata.json`

- [x] **Step 3: Test and implement a deterministic candidate packager**

The packager must reject candidate specs without `reference_source`, a non-six-class table, missing reference metadata, or mismatched ONNX SHA256. It archives the ONNX models, specs, reference arrays, metadata, ONNX checks, a SHA256 manifest, and `RUN_ON_BOARD.txt`; it must not archive `.pt` weights or R2 source images.

- [x] **Step 4: Rebuild the candidate package from those artifacts**

Run the existing package workflow and test archive integrity with `python -m zipfile -t`.

- [x] **Step 5: Run the focused automated suite and diff check**

Run: `& "..\\.venv\\Scripts\\python.exe" -m pytest -q tests/test_incremental_candidate_reference.py tests/test_ascend_deployment_package.py tests/test_ascend_parity.py tests/test_ascend_pipeline_cli.py`

Run: `git diff --check`

- [ ] **Step 6: Commit**

```powershell
git add tools/build_incremental_candidate_reference.py tools/package_incremental_candidate_deployment.py tests/test_incremental_candidate_reference.py tests/test_incremental_candidate_deployment_package.py deployment/README.md tests/test_collaboration_docs.py docs/superpowers/specs/2026-09-03-incremental-real-image-reference-design.md docs/superpowers/plans/2026-09-03-incremental-real-image-reference.md
git commit -m "feat: build incremental references from real images"
```
