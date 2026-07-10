# YOLO Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add audited, leakage-aware YOLO dataset preparation, CPU smoke training, evaluation entry points, and a real YOLO detector backend to the existing agent pipeline.

**Architecture:** Keep restricted source data immutable. Build a reproducible derived dataset under ignored artifacts, wrap Ultralytics behind lazy imports and dependency injection, and preserve the existing `DetectionResult` and `PipelineResult` contracts.

**Tech Stack:** Python 3.10+, NumPy, Pillow, PyYAML, pytest, PyTorch CPU, Ultralytics YOLOv8n.

---

### Task 1: Dataset audit

**Files:**
- Create: `tools/audit_dataset.py`
- Test: `tests/test_dataset_audit.py`

- [ ] **Step 1: Write the failing test**

```python
def test_audit_counts_valid_yolo_dataset(tmp_path):
    root = make_dataset(tmp_path, image_count=2, classes=["soldier", "tank"])
    report = audit_dataset(root)
    assert report.valid
    assert report.image_count == 2
    assert report.label_count == 2
    assert report.box_count == 2
```

- [ ] **Step 2: Verify RED**

Run: `python -m pytest tests/test_dataset_audit.py -v`

Expected: import failure because `tools.audit_dataset` is absent.

- [ ] **Step 3: Implement the audit**

Add immutable report dataclasses and checks for class file, same-stem pairs, five-column labels, integer class IDs, finite normalized coordinates, positive box sizes, image readability and size distribution. The CLI prints JSON and exits nonzero on fatal errors.

- [ ] **Step 4: Verify GREEN and real data**

Run: `python -m pytest tests/test_dataset_audit.py -v`

Run: `python -m tools.audit_dataset D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train`

Expected: 750 images, 750 labels, 2957 boxes, four classes, zero fatal errors. This is the user-confirmed post-revision baseline.

### Task 2: Reproducible grouped split and materialization

**Files:**
- Create: `tools/prepare_yolo_dataset.py`
- Test: `tests/test_dataset_split.py`

- [ ] **Step 1: Write failing deterministic/disjoint tests**

```python
def test_grouped_split_is_deterministic_and_disjoint(sample_records):
    first = split_records(sample_records, seed=20260705, group_span=10)
    second = split_records(sample_records, seed=20260705, group_span=10)
    assert first == second
    assert not (set(first.train) & set(first.val))
    assert not (set(first.train) & set(first.test))
    assert not (set(first.val) & set(first.test))
    assert group_ids(first.train).isdisjoint(group_ids(first.test))
```

- [ ] **Step 2: Verify RED**

Run: `python -m pytest tests/test_dataset_split.py -v`

Expected: import failure.

- [ ] **Step 3: Implement split and artifact creation**

Parse `sensor`, `scene` and numeric ID from the filename. Group IDs by `id // group_span`, stratify groups by sensor and scene, allocate 70/15/15 with a fixed seed, and validate no file or group overlap. Materialize conventional `images/` and `labels/` trees using `os.link`, falling back to `shutil.copy2`. Write `dataset.yaml` and `split_manifest.json` with hashes.

- [ ] **Step 4: Verify GREEN and prepare real data**

Run: `python -m pytest tests/test_dataset_split.py -v`

Run: `python -m tools.prepare_yolo_dataset --source D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train --output artifacts\yolo_dataset --seed 20260705 --group-span 10`

Expected: generated train/val/test trees and a manifest proving disjointness.

### Task 3: YOLO detector backend

**Files:**
- Create: `detection/yolo_backend.py`
- Modify: `pipeline/controller.py`
- Modify: `tools/run_demo.py`
- Test: `tests/test_yolo_backend.py`
- Modify: `tests/test_demo_cli.py`

- [ ] **Step 1: Write failing result-conversion test with an injected fake model**

```python
def test_yolo_backend_converts_multiple_detections(image_item, strategy):
    detector = YoloDetector(Path("best.pt"), model=fake_yolo_result(
        boxes=[[1, 2, 30, 40], [50, 60, 90, 100]],
        scores=[0.9, 0.8], labels=[1, 3]))
    result = detector.detect(image_item, strategy)
    assert result.boxes.shape == (2, 4)
    assert result.labels.tolist() == [1, 3]
```

- [ ] **Step 2: Verify RED**

Run: `python -m pytest tests/test_yolo_backend.py -v`

Expected: import failure.

- [ ] **Step 3: Implement lazy backend and CLI selection**

`YoloDetector` imports Ultralytics only when no model is injected, passes `imgsz`, confidence, NMS IoU and CPU/device options, then converts the first result into contract arrays. `build_demo_pipeline` accepts optional weights. `tools.run_demo` adds `--weights` and `--device` while retaining baseline behavior when weights are omitted.

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_yolo_backend.py tests/test_demo_cli.py -v`

Expected: all tests pass without requiring Ultralytics.

### Task 4: Training and evaluation entry points

**Files:**
- Create: `detection/train_yolo.py`
- Create: `detection/evaluate_yolo.py`
- Create: `configs/yolo_smoke.yaml`
- Create: `configs/yolo_train.yaml`
- Test: `tests/test_yolo_commands.py`

- [ ] **Step 1: Write failing configuration-to-call tests**

```python
def test_smoke_training_uses_cpu_one_epoch(fake_model, smoke_config):
    run_training(smoke_config, model=fake_model)
    fake_model.train.assert_called_once()
    kwargs = fake_model.train.call_args.kwargs
    assert kwargs["device"] == "cpu"
    assert kwargs["epochs"] == 1
    assert kwargs["imgsz"] == 320
```

- [ ] **Step 2: Verify RED**

Run: `python -m pytest tests/test_yolo_commands.py -v`

Expected: import failure.

- [ ] **Step 3: Implement train/evaluate wrappers**

Load YAML, validate paths and fixed seed, lazily construct `YOLO(model_source)`, call `train` or `val`, and save a resolved configuration snapshot. Smoke config uses `yolov8n.yaml`, CPU, one epoch, 320 pixels, batch 4, workers 0, deterministic mode and a small fraction. Formal config uses 640 pixels and requires an explicit local pretrained source.

- [ ] **Step 4: Verify GREEN**

Run: `python -m pytest tests/test_yolo_commands.py -v`

Expected: tests pass using fake models.

### Task 5: Install optional dependencies and execute CPU smoke training

**Files:**
- Modify: `requirements.txt`
- Modify: `pyproject.toml`
- Modify: `README.md`

- [ ] **Step 1: Add a separate training dependency file**

Create `requirements-train.txt` containing compatible pinned major ranges for CPU PyTorch and Ultralytics, while keeping the inference baseline install lightweight.

- [ ] **Step 2: Run all tests before heavy dependency installation**

Run: `python -m pytest -v`

Expected: zero failures.

- [ ] **Step 3: Install training dependencies into the local ignored environment**

Run: `python -m pip install -r requirements-train.txt --target .deps`

Expected: PyTorch and Ultralytics import successfully on CPU.

- [ ] **Step 4: Execute CPU smoke training**

Run: `python -m detection.train_yolo --config configs/yolo_smoke.yaml --data artifacts/yolo_dataset/dataset.yaml`

Expected: one epoch completes and produces a loadable `best.pt` under ignored artifacts.

- [ ] **Step 5: Run the pipeline with YOLO weights**

Run: `python -m tools.run_demo --image D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train\ir_r1_base_air_000001.png --classes D:\Documents\LH\PyTorch\plan\datasets_r1_base_train\datasets_r1_base_train\classes.txt --weights <best.pt> --device cpu --output artifacts\demo_yolo_result.png`

Expected: JSON identifies the YOLO weight version, preserves the public contract and writes a visualization.

- [ ] **Step 6: Final verification**

Run: `python -m pytest -v`

Run: `python -m compileall -q common decision detection incremental pipeline scene_understanding tools`

Expected: zero test failures and zero compile errors. README must state that smoke weights and CPU FPS are not competition metrics.
