# Processed Sensor View Hash Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Permit a documented processed YOLO dataset to build immutable IR/SAR views without relaxing raw-image or frozen-label integrity checks.

**Architecture:** `tools.build_sensor_yolo_views` remains the sole publisher of views. It will derive one explicit policy from the presence of a regular root-level `augmentation_report.md`: raw datasets compare image hashes to the frozen manifest, processed datasets intentionally do not. Both paths keep existing file containment, split membership, stem, class-name, and label SHA256 validation.

**Tech Stack:** Python 3.10+, pytest, pathlib, hashlib, existing atomic view publisher.

---

### Task 1: Lock the processed-dataset contract with failing tests

**Files:**
- Modify: `tests/test_sensor_yolo_views.py`
- Test: `tests/test_sensor_yolo_views.py`

- [x] **Step 1: Add a fixture helper that marks a synthetic fixture as processed**

```python
def _mark_processed(dataset: Path) -> None:
    (dataset / "augmentation_report.md").write_text(
        "# Augmentation Report\n\nMode: `denoise_light`\n", encoding="utf-8"
    )
```

- [x] **Step 2: Add the failing processed-image acceptance test**

```python
def test_processed_dataset_allows_changed_image_bytes_with_augmentation_report(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _mark_processed(dataset)
    (dataset / "images/train/ir_r1_base_air_000000.png").write_bytes(b"processed-image")

    assert _build_sensor_yolo_views(dataset, manifest, output) == EXPECTED_SENSOR_COUNTS
```

- [x] **Step 3: Add the failing safety tests**

```python
def test_undocumented_changed_image_is_rejected(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    (dataset / "images/train/ir_r1_base_air_000000.png").write_bytes(b"changed-image")

    with pytest.raises(ValueError, match="canonical image hash mismatch"):
        _build_sensor_yolo_views(dataset, manifest, output)


def test_processed_dataset_rejects_changed_label(tmp_path: Path) -> None:
    dataset, manifest, output = _make_fixed_dataset(tmp_path)
    _mark_processed(dataset)
    (dataset / "labels/train/ir_r1_base_air_000000.txt").write_bytes(b"changed-label")

    with pytest.raises(ValueError, match="canonical label hash mismatch"):
        _build_sensor_yolo_views(dataset, manifest, output)
```

- [x] **Step 4: Run only these tests and confirm the acceptance test fails for the intended old hash check**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_sensor_yolo_views.py -k "processed_dataset_allows_changed or undocumented_changed or processed_dataset_rejects"
```

Expected: the acceptance test fails with `canonical image hash mismatch`; the two rejection tests pass.

### Task 2: Implement the smallest explicit policy switch

**Files:**
- Modify: `tools/build_sensor_yolo_views.py:258-301`
- Test: `tests/test_sensor_yolo_views.py`

- [x] **Step 1: Add a regular-file policy helper next to `_plan_records`**

```python
def _allows_processed_image_bytes(dataset_root: Path) -> bool:
    report = dataset_root / "augmentation_report.md"
    if not os.path.lexists(report):
        return False
    _require_regular_file(report, "processed dataset augmentation_report.md")
    return True
```

- [x] **Step 2: Compute the policy once and retain raw hash validation by default**

```python
allow_processed_image_bytes = _allows_processed_image_bytes(dataset_root)
...
if not allow_processed_image_bytes and _sha256(resolved_image) != record.image_sha256:
    raise ValueError(f"canonical image hash mismatch: {resolved_image}")
if _sha256(resolved_label) != record.label_sha256:
    raise ValueError(f"canonical label hash mismatch: {resolved_label}")
```

- [x] **Step 3: Run the three focused tests and confirm all pass**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_sensor_yolo_views.py -k "processed_dataset_allows_changed or undocumented_changed or processed_dataset_rejects"
```

Expected: `3 passed`.

- [x] **Step 4: Run the full sensor-view regression suite**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_sensor_yolo_views.py
```

Expected: all sensor-view tests pass.

### Task 3: Validate the training handoff contract and update the GPU instruction

**Files:**
- Modify: `detection/README.md`
- Test: `tests/test_detection_optimization.py`

- [x] **Step 1: Use the processed-view test from Task 1 as the direct end-to-end regression**

The sensor-view fixture contains all fixed IR/SAR split counts and invokes the
actual builder. The optimization fixture intentionally creates only the SAR
subset required by the denoise candidate, so it must not be reused as a
750-image view-builder fixture.

- [x] **Step 2: Update `detection/README.md` at the denoise-light view command**

Add one concise sentence: `denoise_light` changes image bytes by design; the builder keeps frozen split and label checks while allowing only documented processed images to differ from raw image hashes.

- [x] **Step 3: Run the targeted and full regression checks**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_sensor_yolo_views.py tests/test_detection_optimization.py
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q
```

Expected: all tests pass.

- [x] **Step 4: Review changed files and commit only implementation, tests, and the approved design/plan**

```powershell
git diff --check
git status --short
git add tools/build_sensor_yolo_views.py tests/test_sensor_yolo_views.py `
  detection/README.md `
  docs/superpowers/specs/2026-09-08-processed-sensor-view-hash-design.md `
  docs/superpowers/plans/2026-09-08-processed-sensor-view-hash.md
git commit -m "fix: support processed sensor YOLO views"
```
