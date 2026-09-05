# Detection Performance Optimization v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a validation-only, reproducible four-candidate YOLOv8n optimization workflow without changing frozen test evidence, formal model resources, or the Ascend release.

**Architecture:** A single matrix references the existing strict formal IR/SAR configurations and defines isolated candidate overrides. A new `detection.optimization` module validates the matrix, constructs candidate `DetectionExperimentConfig` objects without relaxing `load_experiment_config()`, produces deterministic execution plans, runs one explicitly named candidate through the existing trainer, and compares only `metrics.json` files whose split is `val`. `test_used=false` means test samples, labels and metrics do not affect training, scoring, eligibility or ranking. Full preflight only checks test membership, paths and SHA256 values: it does not decode test images or parse test labels, and records `test_integrity_checked=true`.

**Tech Stack:** Python 3.10+, dataclasses, pathlib, hashlib, json, math, PyYAML, existing Ultralytics detection experiment layer, pytest.

---

## File Map

- Create: `detection/configs/detection_optimization_v1.yaml` - the only four-candidate experiment matrix.
- Create: `detection/optimization.py` - matrix parsing, candidate construction, preflight, training dispatch, and validation leaderboard.
- Create: `tools/run_detection_optimization.py` - `plan`, `train`, and `compare` CLI operations.
- Create: `tests/test_detection_optimization.py` - behavioral and safety boundary tests.
- Modify: `detection/README.md` - operator commands and non-promotion boundary.
- Modify: `tests/test_collaboration_docs.py` - documentation contract assertions.

### Task 1: Freeze the candidate matrix and construction boundary

**Files:**
- Create: `detection/configs/detection_optimization_v1.yaml`
- Create: `detection/optimization.py`
- Create: `tests/test_detection_optimization.py`

- [ ] **Step 1: Write failing matrix tests**

Load the real matrix and use temporary copies with individual fields changed for rejection tests. The canonical matrix shape is shown below with the candidate list abbreviated to one entry:

```python
MATRIX = {
    "version": "detection_optimization_v1",
    "seed": 20260705,
    "selection_split": "val",
    "minimum_map50_gain": 0.005,
    "execution": {"device": "0", "batch": 8, "workers": 4},
    "formal_configs": {
        "IR": "detection/configs/det_ir_v1.yaml",
        "SAR": "detection/configs/det_sar_v1.yaml",
    },
    "candidates": [
        {
            "candidate_id": "det_ir_raw_e50_candidate",
            "sensor_type": "IR",
            "process_version": "raw",
            "data_yaml": "artifacts/yolo_dataset/views/ir/dataset.yaml",
            "epochs": 50,
            "run_name": "det_ir_raw_e50_candidate",
            "output_root": "artifacts/models/detection_candidates/det_ir_raw_e50_candidate",
        }
    ],
}
```

Test these exact behaviors:

```python
def test_matrix_constructs_isolated_candidate_from_strict_formal_config(tmp_path, monkeypatch):
    matrix = load_optimization_matrix(write_matrix_fixture(tmp_path, monkeypatch))
    candidate = build_candidate_config(matrix, "det_ir_raw_e50_candidate")
    assert candidate.model_id == "det_ir_v1"
    assert candidate.detector_id == "det_ir"
    assert candidate.sensor_type == "IR"
    assert candidate.epochs == 50
    assert candidate.device == "0"
    assert candidate.output_root.name == "det_ir_raw_e50_candidate"


def test_matrix_rejects_test_selection(tmp_path, monkeypatch):
    path = write_matrix_fixture(tmp_path, monkeypatch, selection_split="test")
    with pytest.raises(DetectionOptimizationError, match="selection_split must be val"):
        load_optimization_matrix(path)


@pytest.mark.parametrize("field", ["candidate_id", "run_name", "output_root"])
def test_matrix_rejects_duplicate_candidate_identity(tmp_path, monkeypatch, field):
    path = write_duplicate_matrix_fixture(tmp_path, monkeypatch, field)
    with pytest.raises(DetectionOptimizationError, match="unique"):
        load_optimization_matrix(path)
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_detection_optimization.py -p no:cacheprovider
```

Expected: collection fails because `detection.optimization` does not exist.

- [ ] **Step 3: Add the canonical matrix**

Create `detection/configs/detection_optimization_v1.yaml` with exactly the four candidates from the design. Use these shared values:

```yaml
version: detection_optimization_v1
seed: 20260705
selection_split: val
minimum_map50_gain: 0.005
execution:
  device: "0"
  batch: 8
  workers: 4
formal_configs:
  IR: detection/configs/det_ir_v1.yaml
  SAR: detection/configs/det_sar_v1.yaml
```

Use these data and output roots:

```yaml
- candidate_id: det_ir_raw_e50_candidate
  sensor_type: IR
  process_version: raw
  data_yaml: artifacts/yolo_dataset/views/ir/dataset.yaml
  epochs: 50
  run_name: det_ir_raw_e50_candidate
  output_root: artifacts/models/detection_candidates/det_ir_raw_e50_candidate
- candidate_id: det_ir_raw_e100_candidate
  sensor_type: IR
  process_version: raw
  data_yaml: artifacts/yolo_dataset/views/ir/dataset.yaml
  epochs: 100
  run_name: det_ir_raw_e100_candidate
  output_root: artifacts/models/detection_candidates/det_ir_raw_e100_candidate
- candidate_id: det_sar_raw_e50_candidate
  sensor_type: SAR
  process_version: raw
  data_yaml: artifacts/yolo_dataset/views/sar/dataset.yaml
  epochs: 50
  run_name: det_sar_raw_e50_candidate
  output_root: artifacts/models/detection_candidates/det_sar_raw_e50_candidate
- candidate_id: det_sar_denoise_light_e50_candidate
  sensor_type: SAR
  process_version: denoise_light
  data_yaml: artifacts/yolo_dataset_denoise_light/views/sar/dataset.yaml
  epochs: 50
  run_name: det_sar_denoise_light_e50_candidate
  output_root: artifacts/models/detection_candidates/det_sar_denoise_light_e50_candidate
```

Each candidate preserves the formal config's `run_project`, model identity and version. The candidate-owned run name and output root isolate its work, and no candidate output may overlap `artifacts/models/detection/det_ir_v1` or `artifacts/models/detection/det_sar_v1`.

- [ ] **Step 4: Implement strict matrix types and parsing**

Define these public types:

```python
class DetectionOptimizationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CandidateDefinition:
    candidate_id: str
    sensor_type: str
    process_version: str
    data_yaml: Path
    epochs: int
    run_name: str
    output_root: Path


@dataclass(frozen=True, slots=True)
class OptimizationMatrix:
    source_path: Path
    version: str
    seed: int
    selection_split: str
    minimum_map50_gain: float
    device: str
    batch: int
    workers: int
    formal_configs: dict[str, Path]
    candidates: tuple[CandidateDefinition, ...]
```

Implement:

```python
def load_optimization_matrix(path: Path) -> OptimizationMatrix:
    """Load the fixed validation-only candidate matrix without reading datasets."""


def build_candidate_config(
    matrix: OptimizationMatrix,
    candidate_id: str,
) -> DetectionExperimentConfig:
    """Build one isolated candidate from its strict formal sensor config."""
```

The parser must reject duplicate YAML mapping keys at every depth and convert invalid, non-finite or overflowing thresholds into `DetectionOptimizationError`. `build_candidate_config()` must revalidate the canonical formal-config mapping before loading it, call `load_experiment_config()` for the declared formal config, then use `dataclasses.replace()` only for source path, process version, data path, epochs, execution values, run name and output root. It must preserve model ID, detector ID, version, run project, class count, image size, seed, base model, preprocessing, postprocessing and ONNX settings. The resulting training report's `provenance.config_sha256` therefore binds every candidate to the exact matrix bytes.

- [ ] **Step 5: Run Task 1 tests and verify GREEN**

Run the focused test command from Step 2. Expected: all Task 1 tests pass.

- [ ] **Step 6: Commit Task 1**

```powershell
git add detection/configs/detection_optimization_v1.yaml detection/optimization.py tests/test_detection_optimization.py
git commit -m "feat: add detector optimization matrix"
```

### Task 2: Add deterministic preflight and execution plan

**Files:**
- Modify: `detection/optimization.py`
- Modify: `tests/test_detection_optimization.py`

- [ ] **Step 1: Write failing plan and safety tests**

Test the public operation:

```python
def build_execution_plan(
    matrix: OptimizationMatrix,
    *,
    require_datasets: bool = True,
) -> dict[str, object]:
    ...
```

Required assertions:

```python
def test_execution_plan_is_validation_only_and_deterministic(matrix_fixture):
    first = build_execution_plan(matrix_fixture, require_datasets=False)
    second = build_execution_plan(matrix_fixture, require_datasets=False)
    assert first == second
    assert first["selection_split"] == "val"
    assert first["test_access"] is False
    assert all("detection.evaluate" not in item["command"] for item in first["candidates"])


def test_plan_rejects_formal_output_overlap(matrix_with_formal_output):
    with pytest.raises(DetectionOptimizationError, match="formal model directory"):
        build_execution_plan(matrix_with_formal_output, require_datasets=False)


def test_plan_requires_candidate_dataset_when_requested(matrix_fixture):
    with pytest.raises(DetectionOptimizationError, match="dataset YAML does not exist"):
        build_execution_plan(matrix_fixture, require_datasets=True)
```

Add a strict JSON test by recursively checking that every mapping key is a non-empty string and by calling:

```python
json.dumps(plan, sort_keys=True, allow_nan=False)
```

- [ ] **Step 2: Run the new tests and verify RED**

Run:

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_detection_optimization.py -p no:cacheprovider
```

Expected: failures report that `build_execution_plan` is missing.

- [ ] **Step 3: Implement preflight and plan output**

For each candidate, validate:

```python
candidate.seed == 20260705
candidate.base_model == "yolov8n.pt"
candidate.model_input_size == 640
candidate.sensor_type in {"IR", "SAR"}
candidate.detector_id == {"IR": "det_ir", "SAR": "det_sar"}[candidate.sensor_type]
candidate.output_root.is_relative_to(REPOSITORY_ROOT / "artifacts/models/detection_candidates")
candidate.run_project == REPOSITORY_ROOT / "artifacts/runs/detection"
```

When `require_datasets=True`, require each dataset YAML plus its `train.txt`, `val.txt`, and `test.txt`. Require the list lengths to equal the formal sensor counts and bind raw membership, splits, and hashes to `docs/base_split_manifest.csv`. For non-raw candidates also require `split_manifest.csv`, `split_manifest.json`, and `augmentation_report.md` at the processed dataset root; verify every sensor-view path against the processed manifest, treat its `image_sha256` as the canonical raw source hash, require labels to retain the frozen hash, decode only train/val processed images at the formal native size, require the report's sensor-effective mode and heading to match `process_version`, and record deterministic evidence for the actual selected processed bytes and augmentation report. Test images are never decoded and test labels are never parsed; test files are read only for SHA256 integrity evidence.

Each planned command must be a single string in this form:

```text
python -m tools.run_detection_optimization train --matrix detection/configs/detection_optimization_v1.yaml --candidate <candidate_id>
```

The result must contain matrix SHA256, fixed seed, split, threshold, `test_access: false`, execution defaults, and candidates sorted by candidate ID.

- [ ] **Step 4: Run focused and existing detection tests**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_detection_optimization.py tests/test_detection_experiment.py -p no:cacheprovider
```

Expected: all tests pass; formal config rejection behavior remains unchanged.

- [ ] **Step 5: Commit Task 2**

```powershell
git add detection/optimization.py tests/test_detection_optimization.py
git commit -m "feat: validate detector optimization plans"
```

### Task 3: Add explicit training dispatch and validation leaderboard

**Files:**
- Modify: `detection/optimization.py`
- Modify: `tests/test_detection_optimization.py`

- [x] **Step 1: Write failing train-dispatch tests**

Define the operation:

```python
def train_candidate(
    matrix: OptimizationMatrix,
    candidate_id: str,
    *,
    device: str | None = None,
    batch: int | None = None,
    workers: int | None = None,
    trainer: Callable[..., TrainResult] = train_detector,
) -> TrainResult:
    ...
```

The test uses a recording fake trainer and asserts that only the exact requested candidate is passed, `overwrite` is false, the split remains canonical, and no formal output path is used. Cover explicit execution-only overrides for `device`, `batch`, and `workers`; reject an empty device, non-positive batch, or negative worker count. These overrides must not change the candidate ID, data version, epochs, run name, output root, or matrix provenance hash. An unknown ID must raise `DetectionOptimizationError("unknown candidate_id: ...")` before the trainer is called.

- [x] **Step 2: Write failing leaderboard tests**

Define:

```python
def compare_candidates(matrix: OptimizationMatrix) -> dict[str, object]:
    ...
```

Create temporary formal and candidate `metrics.json` fixtures. Assert:

```python
report["status"] == "candidate_comparison_complete"
report["selection_split"] == "val"
report["test_used"] is False
report["rankings"]["IR"][0]["candidate_id"] == "det_ir_raw_e100_candidate"
report["rankings"]["IR"][0]["eligible_for_promotion_review"] is True
report["registry_mutated"] is False
report["pipeline_mutated"] is False
```

Add failures for `split != "val"`, wrong sensor/model ID, config hash drift, weight hash drift, NaN/Infinity, missing candidate metrics and formal baseline metrics. A gain of exactly `0.005` is eligible; a smaller gain is not.

- [x] **Step 3: Run Task 3 tests and verify RED**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_detection_optimization.py -p no:cacheprovider
```

Expected: failures identify missing `train_candidate` and `compare_candidates`.

- [x] **Step 4: Implement dispatch and comparison**

`train_candidate()` must run full preflight first, apply only validated execution overrides with `dataclasses.replace`, and call the existing trainer exactly once with `overwrite=False`.

Before full preflight, acquire an exclusive per-candidate cross-process lock by
atomically creating
`artifacts/optimization_locks/<candidate_id>.lock`. The ignored fixed lock
directory must be a safe non-link, non-reparse path that cannot overlap formal,
candidate or run outputs. Hold the owning descriptor through preflight,
training, postvalidation, atomic provenance writing, rollback and final lock
release. A contending or unsafe lock fails immediately without inspecting
candidate artifacts or calling the trainer. Release only the exact file owned
by the call; if release fails, report it without hiding any primary failure.
A crashed process may leave a stale lock. Recovery is deliberately manual:
only after establishing that no process still owns that exact candidate
operation may the operator remove the exact lock file. Never guess from PID
liveness and never remove candidate or run artifacts as part of stale-lock
recovery.

After training, it must require the exact candidate weight and metrics paths,
validate the trainer report against the effective candidate configuration, and
atomically augment the newly created metrics file with the candidate ID,
matrix hash, validation-only flags, effective `device`/`batch`/`workers`, and
the exact dataset evidence from that preflight. This execution provenance is
part of result identity because batch overrides can change model outcomes.
The exact candidate output root and run directory must be absent before
dispatch. If dispatch or postvalidation fails, remove only newly created exact
candidate roots after verifying that every path remains a non-link,
non-reparse descendant of its approved parent. Preserve both errors if cleanup
cannot complete, and never clean a formal, aliased or arbitrary
trainer-returned path. `train_detector()` uses split-aware dataset validation:
train/val images are decoded for native-size checks, while test is limited to
membership, path and SHA256 integrity.

`compare_candidates()` must parse JSON with `parse_constant` rejection and
`parse_float=Decimal`, validate finite numeric values and exact boolean trust
fields, recompute every candidate configuration and weight SHA256, and rank
separately by sensor using descending `(map50, map50_95, precision, recall,
candidate_id)` with candidate ID as the final deterministic tie-breaker.
Eligibility and gain preserve the parsed decimal values through subtraction
and threshold comparison; only final report fields are converted to finite JSON
numbers for the existing schema. Record:

```python
{
    "candidate_id": definition.candidate_id,
    "sensor_type": definition.sensor_type,
    "process_version": definition.process_version,
    "metrics": metrics,
    "baseline_map50": baseline_map50,
    "map50_gain": float(map50 - baseline_map50),
    "eligible_for_promotion_review": (map50 - baseline_map50) >= Decimal("0.005"),
    "eligibility_reason": "minimum_val_map50_gain_met" or "minimum_val_map50_gain_not_met",
    "weight_sha256": weight_sha256,
    "config_sha256": config_sha256,
}
```

Do not call `evaluate_detector`, registry code, Pipeline code, ONNX export or deployment code.

- [x] **Step 5: Verify Task 3**

Run the focused tests. Expected: all pass.

Execution provenance (2026-09-05): implementation started from clean HEAD
`60227b8` on `codex/performance-evaluation-v1`. The initial RED run reported
`52 failed, 104 passed`, with failures identifying the absent dispatch and
comparison APIs. The focused GREEN run reported `62 passed, 104 deselected`.
The required regression command against optimization and experiment tests then
reported `190 passed in 710.12s`. No candidate training or test evaluation was
run; trainers and artifacts in Task 3 tests were synthetic.

Follow-up review provenance (2026-09-05): six focused regressions first failed
on test-image decoding, unstable float gains, and integer boolean lookalikes.
After the fixes, those six passed together. The required optimization and
experiment regression then reported `196 passed in 548.92s`; no candidate
training or test evaluation was run.

Quality-review hardening provenance (2026-09-05): focused RED probes exposed
transitive test-image decoding in training, lossy JSON float parsing, missing
retry cleanup and path-alias acceptance. After the narrow experiment and
optimization fixes, all 16 focused probes passed. The required optimization
and experiment regression then reported `210 passed in 642.88s`; the real
trainer path was exercised only with a fake YOLO backend, and no candidate
training or test evaluation was run.

Concurrency hardening provenance (2026-09-05): all eight focused lock probes
failed before implementation because same-candidate calls could reach artifact
checks, no lock existed during training, stale and symlink locks were ignored,
release failures could not be reported, and override validation preceded lock
contention. After the atomic per-candidate lock was added, the eight focused
probes passed in `33.28s`. The final required optimization and experiment
regression then reported `218 passed in 673.85s`; no candidate training or test
evaluation was run.

- [x] **Step 6: Commit Task 3**

```powershell
git add detection/optimization.py tests/test_detection_optimization.py
git commit -m "feat: compare detector candidates on validation"
```

### Task 4: Add CLI and operator documentation

**Files:**
- Create: `tools/run_detection_optimization.py`
- Modify: `detection/README.md`
- Modify: `tests/test_detection_optimization.py`
- Modify: `tests/test_collaboration_docs.py`
- Modify: `docs/superpowers/plans/2026-09-05-detection-performance-optimization.md`

- [ ] **Step 1: Write failing CLI tests**

Call `main()` with argument lists and monkeypatched optimization operations. Cover:

```python
assert main(["plan", "--matrix", str(matrix), "--output", str(plan_json), "--skip-dataset-check"]) == 0
assert main(["train", "--matrix", str(matrix), "--candidate", "det_ir_raw_e50_candidate", "--device", "1", "--batch", "4", "--workers", "2"]) == 0
assert main(["compare", "--matrix", str(matrix), "--output", str(leaderboard_json)]) == 0
```

Assert the train operation forwards the three execution-only overrides. Assert existing output paths are rejected unless `--overwrite-artifacts` is supplied for `plan` and `compare`. Cover paths outside the exact report root, `..` escapes, symlink/reparse parents and outputs, directories, special files, non-UTF-8 input, strict JSON/NaN failures, temporary cleanup, formal-weight sentinel preservation, operation stdout redirection, sanitized public paths, and propagation of unexpected programming exceptions. The flag only controls JSON report replacement; it is not passed to candidate training.

- [ ] **Step 2: Run CLI tests and verify RED**

Expected: import fails because `tools.run_detection_optimization` is absent.

- [ ] **Step 3: Implement the CLI**

Use subparsers with these exact operations:

```text
plan --matrix PATH --output PATH [--skip-dataset-check] [--overwrite-artifacts]
train --matrix PATH --candidate ID [--device DEVICE] [--batch N] [--workers N]
compare --matrix PATH --output PATH [--overwrite-artifacts]
```

Load the matrix exactly once and dispatch only `build_execution_plan`, `train_candidate`, or `compare_candidates`. Run each dispatched operation inside `contextlib.redirect_stdout(sys.stderr)` so progress streams directly to stderr without being buffered, while stdout receives exactly one strict JSON success/failure object. Return `0` on success and `2` for handled contract, filesystem, Unicode, YAML, JSON, or value failures; do not catch `KeyboardInterrupt`, `SystemExit`, `MemoryError`, or unexpected programming exceptions. Public JSON must render repository paths as repository-relative POSIX paths and replace the exact repository-root variants in handled lower-layer messages with `.`; external absolute input parents must be represented by a stable non-disclosing placeholder.

For plan/compare, accept output only as a strict child of `artifacts/experiments/detection_optimization_v1/`; reject the report root itself and require a `.json` filename. Reject every model, dataset, deployment, lock, documentation, repository-root, or external path, plus `..` escapes, symlink/reparse output components, directories, and special files. Resolve and lstat every existing parent, and create user-selected missing parents only below the fixed report root. Existing reports require `--overwrite-artifacts`; even then, atomically replace only the exact regular non-link JSON report file. Serialize with UTF-8, indentation, `ensure_ascii=False`, and `allow_nan=False`, read the temporary report back and compare it with the exact result object before promotion, and clean up temporary files on every failure. The overwrite flag must never reach training or authorize dataset, candidate model, formal model, registry, Pipeline, export, or deployment replacement.

- [ ] **Step 4: Add README commands and boundary**

Document these commands in `detection/README.md`:

```powershell
# Generate the processed SAR candidate without changing raw images or labels.
& ".\.venv\Scripts\python.exe" -m tools.make_processed_yolo_dataset --input artifacts\yolo_dataset --output artifacts\yolo_dataset_denoise_light --mode denoise_light

# Publish the SAR-only view for the processed candidate.
& ".\.venv\Scripts\python.exe" -m tools.build_sensor_yolo_views --input artifacts\yolo_dataset_denoise_light --manifest docs\base_split_manifest.csv --output artifacts\yolo_dataset_denoise_light\views

# Validate the four candidates and write an auditable command plan.
& ".\.venv\Scripts\python.exe" -m tools.run_detection_optimization plan --matrix detection\configs\detection_optimization_v1.yaml --output artifacts\experiments\detection_optimization_v1\plan.json

# Train each explicitly selected candidate.
& ".\.venv\Scripts\python.exe" -m tools.run_detection_optimization train --matrix detection\configs\detection_optimization_v1.yaml --candidate det_ir_raw_e50_candidate
& ".\.venv\Scripts\python.exe" -m tools.run_detection_optimization train --matrix detection\configs\detection_optimization_v1.yaml --candidate det_ir_raw_e100_candidate
& ".\.venv\Scripts\python.exe" -m tools.run_detection_optimization train --matrix detection\configs\detection_optimization_v1.yaml --candidate det_sar_raw_e50_candidate
& ".\.venv\Scripts\python.exe" -m tools.run_detection_optimization train --matrix detection\configs\detection_optimization_v1.yaml --candidate det_sar_denoise_light_e50_candidate

# Compare all completed candidates using val metrics only.
& ".\.venv\Scripts\python.exe" -m tools.run_detection_optimization compare --matrix detection\configs\detection_optimization_v1.yaml --output artifacts\experiments\detection_optimization_v1\leaderboard.json
```

State that the operation never evaluates test, never promotes a candidate and never modifies registry/Pipeline/ONNX/OM/board files.

- [ ] **Step 5: Add documentation contract test**

Require the detection README section to contain `selection_split=val`, `test`, `0.005`, all four candidate IDs, all three CLI operations, and the no-promotion boundary.

- [ ] **Step 6: Run focused regression**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q tests/test_detection_optimization.py tests/test_detection_experiment.py tests/test_collaboration_docs.py -p no:cacheprovider
```

Expected: all tests pass.

- [ ] **Step 7: Commit Task 4**

```powershell
git add tools/run_detection_optimization.py detection/README.md tests/test_detection_optimization.py tests/test_collaboration_docs.py docs/superpowers/plans/2026-09-05-detection-performance-optimization.md
git commit -m "feat: add detector optimization workflow"
```

### Task 5: Final verification

**Files:**
- Modify only if a verification-discovered defect requires a scoped fix.

- [ ] **Step 1: Generate a plan without requiring local processed data**

```powershell
& "..\..\.venv\Scripts\python.exe" -m tools.run_detection_optimization plan --matrix detection\configs\detection_optimization_v1.yaml --output artifacts\experiments\detection_optimization_v1\plan.json --skip-dataset-check
```

Expected: `ok=true`, four candidates, `selection_split=val`, and `test_access=false`.

- [ ] **Step 2: Confirm formal resources are unchanged**

Record SHA256 before and after for:

```text
artifacts/models/detection/det_ir_v1/model.pt
artifacts/models/detection/det_sar_v1/model.pt
docs/metrics/ascend_auto_v7.json
```

Expected: hashes remain identical; no generated candidate files are tracked.

- [ ] **Step 3: Run the full test suite**

```powershell
& "..\..\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
```

Expected: all tests pass.

- [ ] **Step 4: Check the final diff**

```powershell
git status --short
git diff --check develop...HEAD
```

Expected: only the planned source, config, test and documentation files differ; no artifacts, weights, datasets or board files are tracked.

## Self-Review

- Spec coverage: the matrix, strict formal-config boundary, preflight, explicit training, val-only comparison, eligibility gate, CLI, documentation and non-promotion rules each map to a task above.
- Scope: R2 cross-validation, model promotion, ONNX/OM conversion and board benchmarking are intentionally excluded from this PR.
- Type consistency: `OptimizationMatrix`, `CandidateDefinition`, `build_candidate_config`, `build_execution_plan`, `train_candidate` and `compare_candidates` use the same names and signatures throughout.
- Safety: every generated report is a strict child of `artifacts/experiments/detection_optimization_v1/`; formal model paths and the frozen test evaluator are never called.
