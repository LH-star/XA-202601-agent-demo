# Official Incremental Round 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prepare the official R2 incremental training data for independent IR and SAR detector updates, and make the existing incremental CLI validate the official Round 1 inputs before GPU training.

**Architecture:** Add one transactional local-data preparation CLI that creates immutable artifact views and portable `incremental_round_1` manifests. Keep the existing proxy API compatible, but add an official preflight path that validates the six-class source, the single sensor route, the registered stage, and the matching base detector before any checkpoint is loaded or YOLO training begins.

**Tech Stack:** Python 3.11, pathlib, csv/json/hashlib/shutil, Pillow, PyYAML, existing YOLO label parser, pytest, Ultralytics only for later GPU training.

---

### Task 1: Add official Round 1 data preparation tests

**Files:**
- Create: `tests/test_official_incremental_round.py`
- Test: `tests/test_incremental_data_config.py`

- [ ] **Step 1: Write a toy official source fixture and failing successful-preparation test**

```python
def test_prepare_round_one_creates_ir_sar_manifests_and_filtered_views(tmp_path: Path) -> None:
    source = _write_official_source(
        tmp_path,
        classes=("soldier", "small_aircraft", "warship", "tank", "patrol_boat", "armored_vehicle"),
        samples=[
            ("ir_r2_inc_sea_000001", "2 0.5 0.5 0.1 0.1\n4 0.4 0.4 0.2 0.2\n"),
            ("sar_r2_inc_urban_000001", "3 0.5 0.5 0.1 0.1\n5 0.4 0.4 0.2 0.2\n"),
        ],
    )
    result = prepare_official_incremental_round(source, tmp_path / "artifacts" / "round_1")

    assert result["total_images"] == 2
    assert result["by_sensor"] == {"IR": 1, "SAR": 1}
    assert _rows(result["ir_manifest"])[0]["stage"] == "incremental_round_1"
    assert _rows(result["sar_manifest"])[0]["split"] == "incremental"
    assert "2 " not in Path(result["ir_label"]).read_text(encoding="utf-8")
    assert "4 " in Path(result["ir_label"]).read_text(encoding="utf-8")
```

- [ ] **Step 2: Run the new test and confirm it fails because the official preparation API does not exist**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_official_incremental_round.py::test_prepare_round_one_creates_ir_sar_manifests_and_filtered_views
```

Expected: FAIL with an import or attribute error for `prepare_official_incremental_round`.

- [ ] **Step 3: Add failing safety tests**

```python
@pytest.mark.parametrize("classes", [
    ("bad_soldier", "small_aircraft", "warship", "tank", "patrol_boat", "armored_vehicle"),
    ("soldier", "small_aircraft", "warship", "tank", "patrol_boat"),
])
def test_prepare_round_one_rejects_incompatible_official_classes(tmp_path, classes):
    source = _write_official_source(tmp_path, classes=classes, samples=[])
    with pytest.raises(ValueError, match="canonical"):
        prepare_official_incremental_round(source, tmp_path / "out")


def test_prepare_round_one_rejects_source_labels_without_new_classes(tmp_path):
    source = _write_official_source(tmp_path, samples=[("ir_r2_inc_sea_000001", "2 0.5 0.5 0.1 0.1\n")])
    with pytest.raises(ValueError, match="new-class"):
        prepare_official_incremental_round(source, tmp_path / "out")
```

- [ ] **Step 4: Run the safety tests and confirm they fail for the missing API**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_official_incremental_round.py
```

Expected: FAIL before implementation.

- [ ] **Step 5: Commit the red test**

```powershell
git add tests/test_official_incremental_round.py
git commit -m "test: define official incremental round preparation"
```

### Task 2: Implement transactional official data preparation

**Files:**
- Create: `incremental/official_round.py`
- Create: `tools/prepare_incremental_round.py`
- Modify: `tools/README.md`
- Test: `tests/test_official_incremental_round.py`

- [ ] **Step 1: Implement the immutable source and class contract**

```python
CANONICAL_OLD_CLASS_IDS = (0, 1, 2, 3)
OFFICIAL_NEW_CLASS_IDS = (4, 5)
OFFICIAL_ROUND_1_STAGE = "incremental_round_1"

def load_and_validate_round_one_classes(source: Path) -> dict[int, str]:
    names = load_class_names_file(source / "classes.txt")
    canonical = load_canonical_class_names()
    if tuple(names[index] for index in canonical) != tuple(canonical.values()):
        raise ValueError("official classes.txt must preserve canonical base class IDs 0..3")
    if set(names) != set(range(6)):
        raise ValueError("official classes.txt must define exactly contiguous IDs 0..5")
    return names
```

- [ ] **Step 2: Implement `prepare_official_incremental_round` with a staging directory**

```python
def prepare_official_incremental_round(source: str | Path, output: str | Path) -> dict[str, object]:
    source_root = Path(source).resolve()
    output_root = Path(output).resolve()
    reject_nonempty_or_overlapping_output(source_root, output_root)
    audit = audit_dataset(source_root)
    if not audit.valid:
        raise ValueError("official incremental source audit failed")
    # Copy classes.txt, then copy every image/label into views/ir or views/sar.
    # Preserve source SHA256 in source_snapshot.json and use only relative manifest paths.
    # Write split=incremental and stage=incremental_round_1 for every row.
    # Publish the completed staging directory atomically only after all hashes validate.
```

The manifest header must remain exactly:

```text
image_path,label_path,split,stage,class_ids,sensor_type,scene_label
```

Each copied label must retain only class IDs 4 and 5. Reject a source label with unknown IDs, malformed YOLO values, or no new-class annotation; never edit the source label.

- [ ] **Step 3: Add the CLI with typed JSON output**

```python
parser = argparse.ArgumentParser(description="Prepare official incremental_round_1 data")
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path("artifacts") / "incremental_round_1")
args = parser.parse_args(argv)
summary = prepare_official_incremental_round(args.source, args.output)
print(json.dumps({"ok": True, **summary}, ensure_ascii=False, allow_nan=False))
```

On expected `OSError`, `ValueError`, or `AgentError`, print one stdout JSON error object and exit 2. Do not catch arbitrary exceptions.

- [ ] **Step 4: Run the focused preparation tests and make them pass**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_official_incremental_round.py
```

Expected: PASS.

- [ ] **Step 5: Document the new CLI without personal paths**

Add this public command pattern to `tools/README.md`:

```powershell
& ".\.venv\Scripts\python.exe" -m tools.prepare_incremental_round `
  --source "D:\path\to\datasets_r2_inc_train" `
  --output artifacts\incremental_round_1
```

- [ ] **Step 6: Commit the data preparation feature**

```powershell
git add incremental/official_round.py tools/prepare_incremental_round.py tools/README.md tests/test_official_incremental_round.py
git commit -m "feat: prepare official incremental round one data"
```

### Task 3: Add official IR/SAR configuration and preflight validation

**Files:**
- Create: `incremental/configs/official_round_1_ir.yaml`
- Create: `incremental/configs/official_round_1_sar.yaml`
- Modify: `incremental/data_config.py`
- Modify: `incremental/train_incremental.py`
- Create: `tests/test_official_incremental_preflight.py`
- Test: `tests/test_incremental_data_config.py`

- [ ] **Step 1: Write failing official preflight tests**

```python
def test_official_preflight_accepts_matching_ir_manifest_and_detector(tmp_path):
    config = _official_config(tmp_path, detector_id="det_ir", sensor_type="IR")
    result = validate_official_incremental_preflight(config)
    assert result["stage"] == "incremental_round_1"
    assert result["sensor_type"] == "IR"
    assert result["new_class_ids"] == [4, 5]


def test_official_preflight_rejects_sar_row_in_ir_manifest(tmp_path):
    config = _official_config(tmp_path, detector_id="det_ir", sensor_type="IR", manifest_sensor="SAR")
    with pytest.raises(SystemExit, match="sensor"):
        validate_official_incremental_preflight(config)
```

- [ ] **Step 2: Run the tests and confirm they fail because the official preflight is absent**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_official_incremental_preflight.py
```

Expected: FAIL with an import or attribute error for `validate_official_incremental_preflight`.

- [ ] **Step 3: Implement official preflight without changing the proxy API**

```python
def validate_official_incremental_preflight(config: dict[str, Any]) -> dict[str, object]:
    official = config.get("official_round")
    if official != {"stage": "incremental_round_1", "sensor_type": "IR"}:
        raise SystemExit("official_round must declare incremental_round_1 and one sensor")
    if config["experiment"]["proxy_split"]["old_class_ids"] != [0, 1, 2, 3]:
        raise SystemExit("official Round 1 must preserve old class IDs 0..3")
    if config["experiment"]["proxy_split"]["new_class_ids"] != [4, 5]:
        raise SystemExit("official Round 1 new class IDs must be [4, 5]")
    # Load the manifest with allowed_incremental_stages={"incremental_round_1"}.
    # Require split=incremental, the matching sensor only, and class IDs within 0..5.
```

`--dry-run` must call this preflight before printing success. It must not invoke Ultralytics or create a checkpoint. Existing `no_old_data_v1.yaml` keeps its current proxy behavior.

- [ ] **Step 4: Add the two official configurations**

The IR configuration must use the following shape; SAR differs only in `sensor_type`, `detector_id`, model version, manifest and output directory:

```yaml
experiment:
  name: official_incremental_round_1_ir
  method: kd_lwf
  seed: 20260705
  data_version: datasets_r2_inc_train
  proxy_split:
    old_class_ids: [0, 1, 2, 3]
    new_class_ids: [4, 5]
official_round:
  stage: incremental_round_1
  sensor_type: IR
incremental_data:
  manifest: artifacts/incremental_round_1/views/ir/incremental_manifest.csv
  classes_path: artifacts/incremental_round_1/classes.txt
  class_filter: [4, 5]
  stage_filter: [incremental_round_1]
base_model:
  checkpoint: null
  detector_id: det_ir
  model_version: det_ir_v1
  class_count: 4
```

- [ ] **Step 5: Run focused preflight and compatibility tests**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_official_incremental_preflight.py `
  tests/test_incremental_data_config.py `
  tests/test_incremental_training.py
```

Expected: PASS.

- [ ] **Step 6: Commit the formal preflight path**

```powershell
git add incremental/data_config.py incremental/train_incremental.py incremental/configs/official_round_1_ir.yaml incremental/configs/official_round_1_sar.yaml tests/test_official_incremental_preflight.py
git commit -m "feat: validate official incremental ir sar routes"
```

### Task 4: Update handoff documentation and perform local official-data acceptance

**Files:**
- Modify: `incremental/README.md`
- Modify: `docs/issue_backlog.md`
- Modify: `docs/data-revisions.md`
- Modify: `docs/manifest_schema.md`
- Test: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Update documentation tests first**

```python
def test_incremental_docs_record_official_round_one_boundary():
    readme = (ROOT / "incremental" / "README.md").read_text(encoding="utf-8")
    assert "datasets_r2_inc_train" in readme
    assert "patrol_boat" in readme
    assert "armored_vehicle" in readme
    assert "IR 100" in readme
    assert "SAR 40" in readme
    assert "不得使用 base" in readme
```

- [ ] **Step 2: Run the documentation test and confirm it fails before the update**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py -k official_round_one
```

Expected: FAIL because the docs still say the official package is unavailable.

- [ ] **Step 3: Update the owner-facing documents**

Document the verified counts, source restriction, six-class mapping, IR/SAR split, local artifact location, two dry-run commands, pending official test data, and the required return files. Remove every statement that official incremental training data has not yet arrived.

- [ ] **Step 4: Run actual local preparation, without changing source data**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m tools.prepare_incremental_round `
  --source "D:\Documents\LH\PyTorch\datasets_r2_inc_train\datasets_r2_inc_train" `
  --output artifacts\incremental_round_1
```

Expected: success JSON reports 140 total, IR 100, SAR 40, classes 0..5, and no audit issue.

- [ ] **Step 5: Run both official dry-runs**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m incremental.train_incremental `
  --config incremental\configs\official_round_1_ir.yaml --dry-run
& ".\.venv\Scripts\python.exe" -m incremental.train_incremental `
  --config incremental\configs\official_round_1_sar.yaml --dry-run
```

Expected: each prints its detector route and confirms `incremental_round_1`; neither starts YOLO training or writes a checkpoint.

- [ ] **Step 6: Run the full suite and capture evidence**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
git diff --check
git status --short
```

Expected: all tests pass; generated `artifacts/` stays ignored; only source, tests, configs and documentation are staged.

- [ ] **Step 7: Commit docs and acceptance tests**

```powershell
git add incremental/README.md docs/issue_backlog.md docs/data-revisions.md docs/manifest_schema.md tests/test_collaboration_docs.py
git commit -m "docs: record official incremental round one handoff"
```
