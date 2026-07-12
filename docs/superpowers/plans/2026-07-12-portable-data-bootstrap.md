# Portable Data Bootstrap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every member one deterministic command that verifies the same 750-source dataset and materializes the frozen 540/104/106 split with portable manifests.

**Architecture:** Commit one path-free canonical split and configuration. Reuse the existing audit/materialization code, add strict canonical assignment and a bootstrap coordinator, and make all tracked manifests resolve paths relative to their own file while retaining absolute-path compatibility.

**Tech Stack:** Python 3.11, pathlib, csv/json, PyYAML, Pillow, NumPy, pytest.

---

### Task 1: Freeze and validate the canonical split

**Files:**
- Create: `configs/data_split_v1.yaml`
- Create: `docs/base_split_manifest.csv`
- Modify: `tests/test_data_engineering_manifests.py`

- [ ] **Step 1: Add a failing repository-data contract test**

```python
def test_canonical_base_split_is_path_free_and_frozen():
    config = yaml.safe_load((ROOT / "configs/data_split_v1.yaml").read_text(encoding="utf-8"))
    with (ROOT / config["canonical_manifest"]).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 750
    assert Counter(row["split"] for row in rows) == {"train": 540, "val": 104, "test": 106}
    assert len({row["filename"] for row in rows}) == 750
    assert all(Path(row["filename"]).name == row["filename"] for row in rows)
    assert all(len(row["image_sha256"]) == 64 and len(row["label_sha256"]) == 64 for row in rows)
```

- [ ] **Step 2: Run the test and confirm it fails because the files do not exist**

Run:

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_data_engineering_manifests.py::test_canonical_base_split_is_path_free_and_frozen
```

Expected: FAIL with `FileNotFoundError` for `configs/data_split_v1.yaml`.

- [ ] **Step 3: Add the canonical configuration**

```yaml
version: base_split_v1
canonical_manifest: docs/base_split_manifest.csv
seed: 20260705
group_span: 10
expected_counts:
  train: 540
  val: 104
  test: 106
classes:
  - soldier
  - small_aircraft
  - warship
  - tank
```

- [ ] **Step 4: Mechanically derive the path-free canonical CSV from the verified local split**

Read `D:/Documents/LH/PyTorch/plan/artifacts/yolo_dataset/split_manifest.csv`, select exactly `filename,split,group,sensor_type,scene_label,image_sha256,label_sha256`, sort by filename, and write UTF-8 CSV to `docs/base_split_manifest.csv`. Do not copy `image_path` or `label_path`.

- [ ] **Step 5: Run the canonical test**

Expected: PASS with exactly 750 unique rows and 540/104/106.

### Task 2: Add manifest-relative path support

**Files:**
- Create: `data_pipeline/manifest_paths.py`
- Modify: `data_pipeline/dataset.py`
- Modify: `tools/prepare_yolo_dataset.py`
- Modify: `tools/build_scene_manifest.py`
- Modify: `tools/build_incremental_manifest.py`
- Modify: `tests/test_data_engineering_manifests.py`

- [ ] **Step 1: Add failing relative-path tests**

```python
def test_split_and_downstream_manifests_use_relative_paths(tmp_path: Path):
    dataset = make_yolo_dataset(tmp_path)
    scene = tmp_path / "docs" / "scene.csv"
    incremental = tmp_path / "docs" / "incremental.csv"
    build_scene_manifest(dataset, scene, "raw")
    build_incremental_manifest(dataset, incremental)
    with (dataset / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        split_row = next(csv.DictReader(handle))
    with scene.open(newline="", encoding="utf-8") as handle:
        scene_row = next(csv.DictReader(handle))
    with incremental.open(newline="", encoding="utf-8") as handle:
        incremental_row = next(csv.DictReader(handle))
    assert not Path(split_row["image_path"]).is_absolute()
    assert not Path(scene_row["image_path"]).is_absolute()
    assert not Path(incremental_row["label_path"]).is_absolute()
    assert MultiModalManifestDataset(scene, mode="classification")[0]["image"].size == (16, 16)
    assert MultiModalManifestDataset(incremental, mode="detection")[0]["labels"].shape[1] == 5
```

Also add an absolute-path compatibility test that constructs a one-row manifest with an absolute image path and confirms it still loads.

- [ ] **Step 2: Verify RED**

Expected: FAIL because current manifests contain resolved absolute paths and Dataset resolves relative paths against process CWD.

- [ ] **Step 3: Implement focused path helpers**

```python
def resolve_manifest_path(value: str, manifest_path: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (Path(manifest_path).resolve().parent / path).resolve()


def path_relative_to_manifest(target: str | Path, manifest_path: str | Path) -> str:
    relative = os.path.relpath(Path(target).resolve(), Path(manifest_path).resolve().parent)
    return Path(relative).as_posix()
```

- [ ] **Step 4: Write dataset-root-relative split paths**

In `materialize_dataset`, store `images/<split>/<filename>` and `labels/<split>/<filename>` in CSV/JSON rather than `str(image_target)` and `str(label_target)`.

- [ ] **Step 5: Resolve split paths and write output-relative downstream paths**

`build_scene_manifest` and `build_incremental_manifest` resolve split rows relative to `split_manifest.csv` or `split_manifest.json`, then write each target relative to their own output CSV.

- [ ] **Step 6: Update Dataset**

Resolve `image_path` and `label_path` with `resolve_manifest_path(..., self.manifest_path)` before opening them.

- [ ] **Step 7: Run focused tests**

Expected: relative-path and old-absolute-path tests pass.

### Task 3: Enforce canonical split materialization

**Files:**
- Modify: `tools/prepare_yolo_dataset.py`
- Modify: `tests/test_dataset_split.py`

- [ ] **Step 1: Add failing canonical assignment and hash-rejection tests**

Create a small canonical CSV from test records, reverse input record order, and assert `split_records_from_manifest(records, csv_path, group_span)` follows the CSV exactly. Modify one label after writing the canonical hash and assert the function raises `ValueError` containing the filename and `label_sha256 mismatch`.

- [ ] **Step 2: Verify RED**

Expected: FAIL because `split_records_from_manifest` does not exist.

- [ ] **Step 3: Implement strict canonical parsing**

```python
def split_records_from_manifest(
    records: Sequence[DatasetRecord], manifest_path: str | Path, group_span: int
) -> DatasetSplit:
    # Validate required columns, unique filenames, exact source/canonical filename sets,
    # split values, sensor/scene identity, image hash, label hash and group identity.
    # Return sorted DatasetSplit and call _validate_split.
```

Errors identify missing/extra filename sets or the exact mismatched filename. No row is skipped.

- [ ] **Step 4: Extend CLI compatibly**

Add optional `--split-manifest`. When provided, use canonical assignment; otherwise preserve existing seeded splitting. Record `split_version` and `canonical_manifest` in generated JSON metadata.

- [ ] **Step 5: Run split tests**

Expected: seeded legacy mode and strict canonical mode both pass.

### Task 4: Build the one-command bootstrap coordinator

**Files:**
- Create: `tools/bootstrap_local_data.py`
- Create: `tests/test_data_bootstrap.py`

- [ ] **Step 1: Add failing bootstrap success and mismatch tests**

Use temporary source data, a temporary config and canonical CSV. Assert `bootstrap_local_data(...)` creates the exact split, returns `ok=True`, and that a changed label raises `ValueError`. Assert the public parser does not expose `--seed` or `--group-span`.

- [ ] **Step 2: Verify RED**

Expected: import failure because `tools.bootstrap_local_data` does not exist.

- [ ] **Step 3: Implement config loading and repository-relative config paths**

Resolve `canonical_manifest` relative to the repository root containing the config's `configs/` directory. Validate version, counts, classes, positive group-span and required canonical file.

- [ ] **Step 4: Implement bootstrap orchestration**

```python
def bootstrap_local_data(
    source: str | Path,
    config_path: str | Path,
    output: str | Path,
    scene_manifest: str | Path,
    incremental_manifest: str | Path,
) -> dict[str, object]:
    report = audit_dataset(source)
    if not report.valid:
        raise ValueError("source dataset audit failed")
    records, classes = load_records(source)
    # validate classes, strict canonical split, materialize, and load first/last
    # scene and incremental samples from the tracked relative manifests.
```

The CLI prints standard JSON and returns 2 for `ValueError`, `OSError` or invalid audit; it never modifies source data.

- [ ] **Step 5: Run bootstrap tests**

Expected: success, mismatch rejection and parser-boundary tests pass.

### Task 5: Regenerate tracked portable manifests and documentation

**Files:**
- Modify: `docs/scene_manifest.csv`
- Modify: `docs/incremental_split_manifest.csv`
- Modify: `README.md`
- Modify: `data_pipeline/README.md`
- Modify: `docs/data_engineering_handoff.md`
- Modify: `docs/manifest_schema.md`
- Modify: `docs/call_examples.md`
- Modify: `docs/issue_backlog.md`
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Add failing documentation assertions**

Require the root README and data README to mention `tools.bootstrap_local_data`, `base_split_v1`, `docs/base_split_manifest.csv`, “普通成员不得自行选择 seed”, and that Git pull does not distribute restricted images.

- [ ] **Step 2: Regenerate portable tracked manifests**

Use the current canonical local `artifacts/yolo_dataset` with the updated builders. Verify every tracked path is relative to `docs/`, contains no drive letter and contains no `.worktrees` segment.

- [ ] **Step 3: Update all six documents**

Make bootstrap the first command for students 3/4/5. Explain data ownership, canonical split identity, local artifacts, hash mismatch failures, legacy seeded mode for data-maintainer experiments, and exact output locations.

- [ ] **Step 4: Run focused documentation and data tests**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_dataset_split.py tests/test_data_engineering_manifests.py tests/test_data_bootstrap.py tests/test_collaboration_docs.py
```

Expected: all focused tests pass.

### Task 6: Real-data and full-suite verification

**Files:**
- Verify all files changed in Tasks 1-5

- [ ] **Step 1: Run bootstrap against the real 750-sample source into a temporary artifact root**

```powershell
& "..\..\.venv\Scripts\python.exe" -m tools.bootstrap_local_data `
  --source "D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train" `
  --output artifacts\bootstrap_verification
```

Expected JSON: `ok=true`, split version `base_split_v1`, counts 540/104/106, all hashes verified.

- [ ] **Step 2: Verify manifest portability and Dataset reads**

Check all four manifests have 750 rows, tracked manifests contain no absolute paths, all split stems match, and classification/detection Dataset first and last samples load.

- [ ] **Step 3: Run full tests**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
```

Expected: all tests pass.

- [ ] **Step 4: Check diff scope**

```powershell
git diff --check
git status --short
```

Expected: only the approved code, config, canonical/portable manifests, docs, design/plan and tests are changed. Root-worktree generated manifests and untracked architecture PNGs are not included.
