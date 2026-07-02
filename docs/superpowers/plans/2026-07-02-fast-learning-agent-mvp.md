# Fast Learning Agent MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a locally runnable, contract-first MVP that executes scene understanding, task decision, target detection, fallback handling, incremental metrics, model promotion checks, and end-to-end timing on the supplied images.

**Architecture:** Use a modular Python monolith with immutable dataclass contracts and Protocol interfaces. Lightweight deterministic baselines run locally; detector backends remain replaceable by ONNX or Ascend ACL implementations without changing the controller.

**Tech Stack:** Python 3.10+, NumPy, Pillow, PyYAML, pytest, standard-library dataclasses/logging/pathlib; optional ONNX/ACL dependencies isolated behind adapters.

---

## File map

- `pyproject.toml`: package metadata, dependencies, pytest settings.
- `configs/base.yaml`: fixed seed, dataset path, thresholds, promotion gates.
- `common/contracts.py`: immutable public result types and validation.
- `common/errors.py`: typed recoverable, input, data-safety and system errors.
- `common/config.py`: configuration loading and validation.
- `common/reproducibility.py`: fixed random seeds.
- `scene_understanding/interface.py`, `baseline.py`: scene protocol and deterministic baseline.
- `decision/interface.py`, `rule_based.py`: decision protocol and strategy rules.
- `detection/interface.py`, `baseline.py`, `postprocess.py`: detector protocol, local baseline and coordinate-safe postprocessing.
- `pipeline/fallbacks.py`, `telemetry.py`, `controller.py`: safe defaults, structured traces and orchestration.
- `incremental/evaluator.py`, `buffer.py`: New-mAP/KRR metrics and sample metadata buffer.
- `models/registry.py`: atomic candidate metadata promotion and rollback pointer.
- `deployment/acl_backend.py`, `export_onnx.py`, `benchmark.py`: unavailable-backend contract, export checks and full-chain benchmark.
- `tools/audit_dataset.py`, `create_splits.py`, `run_pipeline.py`: command-line entry points.
- `tests/`: unit, contract and end-to-end tests.
- `README.md`, `datasets/README.md`: commands, I/O and acceptance criteria.

### Task 1: Project foundation and public contracts

**Files:**
- Create: `pyproject.toml`
- Create: `configs/base.yaml`
- Create: `common/__init__.py`
- Create: `common/contracts.py`
- Create: `common/errors.py`
- Create: `common/config.py`
- Create: `common/reproducibility.py`
- Test: `tests/test_contracts.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing contract tests**

```python
def test_detection_result_rejects_mismatched_lengths():
    with pytest.raises(ContractError, match="same length"):
        DetectionResult(
            boxes=np.zeros((2, 4)), scores=np.ones(1), labels=np.zeros(2),
            inference_time=0.1, model_version="baseline-0.1.0")

def test_scene_result_rejects_out_of_range_quality():
    with pytest.raises(ContractError, match="\[0, 1\]"):
        SceneResult("air", "ir", 1.2, 0, 0, 0, 0.8)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `python -m pytest tests/test_contracts.py -v`

Expected: collection fails because `common.contracts` does not exist.

- [ ] **Step 3: Implement immutable contracts and validation**

Implement the exact fields approved in the design. Validate shapes, lengths, finite values, non-negative times, `[0,1]` values, sensor enum `ir|sar|unknown`, scene enum `air|sea|urban|forest|unknown`, and `(width,height)` positive input size.

- [ ] **Step 4: Write and verify failing config test**

```python
def test_load_config_requires_existing_classes_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("seed: 42\ndataset:\n  classes_file: missing.txt\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="classes_file"):
        load_config(path)
```

Run: `python -m pytest tests/test_config.py -v`

Expected: FAIL because `load_config` is absent.

- [ ] **Step 5: Implement config and fixed seed support**

`load_config()` resolves relative paths against the configuration file, validates required keys and never invents a dataset directory. `set_seed()` seeds `random` and NumPy.

- [ ] **Step 6: Verify GREEN**

Run: `python -m pytest tests/test_contracts.py tests/test_config.py -v`

Expected: all tests pass.

### Task 2: Dataset audit and leakage-safe manifests

**Files:**
- Create: `datasets/README.md`
- Create: `tools/__init__.py`
- Create: `tools/audit_dataset.py`
- Create: `tools/create_splits.py`
- Test: `tests/test_dataset_tools.py`

- [ ] **Step 1: Write failing audit test**

```python
def test_audit_rejects_class_outside_classes_file(yolo_dataset):
    yolo_dataset.label.write_text("4 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    report = audit_dataset(yolo_dataset.root)
    assert report.valid is False
    assert report.invalid_class_ids == 1
```

- [ ] **Step 2: Verify RED**

Run: `python -m pytest tests/test_dataset_tools.py::test_audit_rejects_class_outside_classes_file -v`

Expected: FAIL because audit module is absent.

- [ ] **Step 3: Implement audit**

Audit image/label pairing, `classes.txt`, five-column YOLO rows, finite normalized coordinates, positive box sizes, image dimensions, sensor/scene filename tokens, SHA-256 duplicates and summary counts. Return a structured report and non-zero CLI status when invalid.

- [ ] **Step 4: Write failing deterministic split test**

```python
def test_split_is_deterministic_and_disjoint(valid_manifest):
    first = create_splits(valid_manifest, seed=20260702)
    second = create_splits(valid_manifest, seed=20260702)
    assert first == second
    assert set(first.train).isdisjoint(first.val)
    assert set(first.train).isdisjoint(first.test)
    assert set(first.val).isdisjoint(first.test)
```

- [ ] **Step 5: Implement grouped stratified split**

Use sensor and scene as strata. Reserve deterministic train/validation/test manifests and record SHA-256 hashes. Never infer IR/SAR pairing; same-suffix files remain independent unless a future pairing manifest explicitly groups them.

- [ ] **Step 6: Verify GREEN and real-data audit**

Run: `python -m pytest tests/test_dataset_tools.py -v`

Run: `python -m tools.audit_dataset datasets_r1_base_train/datasets_r1_base_train`

Expected: tests pass; real report states 750 images, 750 labels, 2956 boxes and zero fatal errors.

### Task 3: Scene and decision models

**Files:**
- Create: `scene_understanding/__init__.py`
- Create: `scene_understanding/interface.py`
- Create: `scene_understanding/baseline.py`
- Create: `decision/__init__.py`
- Create: `decision/interface.py`
- Create: `decision/rule_based.py`
- Test: `tests/test_scene_decision.py`

- [ ] **Step 1: Write failing scene tests**

```python
def test_scene_baseline_uses_hint_without_claiming_pairing(ir_item):
    result = BaselineSceneAnalyzer().analyze(ir_item)
    assert result.sensor_type == "ir"
    assert "paired" not in " ".join(result.warnings).lower()

def test_scene_baseline_returns_unknown_without_reliable_sensor_hint(item):
    result = BaselineSceneAnalyzer().analyze(item)
    assert result.sensor_type == "unknown"
```

- [ ] **Step 2: Verify RED, implement and verify GREEN**

Run before implementation: `python -m pytest tests/test_scene_decision.py -v`

Expected: import failure.

Implement filename-metadata parsing as an explicit MVP baseline plus simple image quality statistics. It must emit warnings that the baseline is metadata-assisted and must not claim learned accuracy.

- [ ] **Step 3: Add failing decision test**

```python
def test_low_confidence_scene_uses_safe_detector_strategy():
    strategy = RuleBasedPlanner().plan(scene_result(confidence=0.1))
    assert strategy.detector_name == "baseline"
    assert strategy.fallback_used is True
```

- [ ] **Step 4: Implement rule planner and verify GREEN**

Rules map scene/sensor/quality to preprocessing mode and thresholds from configuration; unknown or low-confidence input uses safe defaults.

Run: `python -m pytest tests/test_scene_decision.py -v`

Expected: all tests pass.

### Task 4: Detection baseline and postprocessing

**Files:**
- Create: `detection/__init__.py`
- Create: `detection/interface.py`
- Create: `detection/baseline.py`
- Create: `detection/postprocess.py`
- Test: `tests/test_detection.py`

- [ ] **Step 1: Write failing detector contract test**

```python
def test_baseline_detector_returns_contract_valid_result(image_item, strategy):
    result = BaselineDetector(class_count=4).detect(image_item, strategy)
    assert result.boxes.shape[1:] == (4,)
    assert len(result.boxes) == len(result.scores) == len(result.labels)
    assert result.model_version == "baseline-0.1.0"
```

- [ ] **Step 2: Verify RED and implement deterministic baseline**

Run: `python -m pytest tests/test_detection.py -v`

Expected: import failure.

Implement a lightweight image-content baseline using thresholding and connected-region bounding boxes. It is a functional smoke-test detector, not a competition-accuracy claim. Use only NumPy/Pillow-compatible operations.

- [ ] **Step 3: Write failing coordinate restoration and NMS tests**

```python
def test_letterbox_coordinates_restore_to_original_image():
    restored = restore_boxes(np.array([[64, 64, 320, 256]], dtype=float),
                             input_size=(640, 640), original_size=(640, 512))
    np.testing.assert_allclose(restored[0], [64, 0, 320, 192])

def test_nms_suppresses_overlapping_same_class_boxes():
    kept = class_aware_nms(boxes, scores, labels, iou_threshold=0.5)
    assert kept.tolist() == [0, 2]
```

- [ ] **Step 4: Implement postprocessing and verify GREEN**

Run: `python -m pytest tests/test_detection.py -v`

Expected: all tests pass.

### Task 5: Pipeline, telemetry and fallbacks

**Files:**
- Create: `pipeline/__init__.py`
- Create: `pipeline/fallbacks.py`
- Create: `pipeline/telemetry.py`
- Create: `pipeline/controller.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing end-to-end test**

```python
def test_pipeline_returns_all_stage_results(sample_image, pipeline):
    result = pipeline.run(sample_image)
    assert result.scene.sensor_type in {"ir", "sar", "unknown"}
    assert result.strategy.detector_name
    assert result.detections.model_version
    assert result.total_time > 0
    assert result.end_to_end_fps > 0
```

- [ ] **Step 2: Verify RED and implement controller**

Run: `python -m pytest tests/test_pipeline.py -v`

Expected: import failure.

Implement image loading, stage timing, UUID trace IDs, result assembly and JSON-safe serialization.

- [ ] **Step 3: Write failing fallback tests**

```python
def test_pipeline_falls_back_when_scene_model_fails(sample_image, failing_scene_pipeline):
    result = failing_scene_pipeline.run(sample_image)
    assert result.scene.scene_type == "unknown"
    assert result.strategy.fallback_used is True
    assert result.scene.warnings
```

- [ ] **Step 4: Implement typed fallbacks and verify GREEN**

Only `RecoverableModelError` triggers fallback. Input, data-safety and system errors propagate. If both primary and baseline detector fail, return an empty contract-valid detection with warnings.

Run: `python -m pytest tests/test_pipeline.py -v`

Expected: all tests pass.

### Task 6: Incremental metrics and registry

**Files:**
- Create: `incremental/__init__.py`
- Create: `incremental/evaluator.py`
- Create: `incremental/buffer.py`
- Create: `models/__init__.py`
- Create: `models/registry.py`
- Test: `tests/test_incremental.py`
- Test: `tests/test_registry.py`

- [ ] **Step 1: Write failing KRR tests**

```python
def test_krr_is_old_after_divided_by_old_before():
    assert calculate_krr(old_before=0.8, old_after=0.72) == pytest.approx(0.9)

def test_krr_rejects_zero_baseline():
    with pytest.raises(MetricNotComparable):
        calculate_krr(old_before=0.0, old_after=0.0)
```

- [ ] **Step 2: Verify RED, implement metrics, verify GREEN**

Run: `python -m pytest tests/test_incremental.py -v`

Expected before implementation: import failure; after implementation: pass.

- [ ] **Step 3: Write failing promotion test**

```python
def test_registry_rejects_candidate_below_krr_gate(tmp_path):
    registry = ModelRegistry(tmp_path, min_new_map=0.4, min_krr=0.8)
    result = registry.evaluate_and_promote(candidate(), metrics(new_map=0.6, krr=0.7))
    assert result.promoted is False
    assert registry.active_version is None
```

- [ ] **Step 4: Implement atomic metadata registry and verify GREEN**

Promotion writes candidate metadata/checksums first, then atomically replaces the active-version pointer. Rejection preserves the current pointer and records a reason. No weight training is claimed in MVP.

Run: `python -m pytest tests/test_registry.py -v`

Expected: all tests pass.

### Task 7: Deployment boundary and benchmark

**Files:**
- Create: `deployment/__init__.py`
- Create: `deployment/acl_backend.py`
- Create: `deployment/export_onnx.py`
- Create: `deployment/benchmark.py`
- Create: `deployment/convert_om.sh`
- Test: `tests/test_deployment.py`

- [ ] **Step 1: Write failing unavailable-device test**

```python
def test_acl_backend_reports_unavailable_without_cann():
    backend = ACLBackend()
    assert backend.is_available() is False
    with pytest.raises(BackendUnavailable, match="CANN"):
        backend.load(Path("model.om"))
```

- [ ] **Step 2: Verify RED and implement explicit deployment boundary**

Run: `python -m pytest tests/test_deployment.py -v`

Expected: import failure.

The adapter performs no fake inference. It reports missing ACL/CANN clearly. Export checks enforce static `(1,3,H,W)` input metadata and record unsupported-operation findings when an ONNX artifact exists.

- [ ] **Step 3: Add benchmark test and implementation**

```python
def test_benchmark_reports_full_chain_metrics(pipeline, sample_images):
    report = benchmark(pipeline, sample_images, warmup=1)
    assert report.samples == len(sample_images)
    assert report.fps > 0
    assert report.p95_latency >= report.p50_latency > 0
```

Run: `python -m pytest tests/test_deployment.py -v`

Expected after implementation: all tests pass.

### Task 8: CLI, documentation and full verification

**Files:**
- Create: `tools/run_pipeline.py`
- Create: `README.md`
- Modify: `configs/base.yaml`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI test**

```python
def test_cli_outputs_pipeline_json(sample_image, config_path, capsys):
    exit_code = main(["--config", str(config_path), "--image", str(sample_image)])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["scene"]["sensor_type"] in {"ir", "sar", "unknown"}
    assert payload["detections"]["model_version"]
```

- [ ] **Step 2: Verify RED, implement CLI, verify GREEN**

Run: `python -m pytest tests/test_cli.py -v`

Expected before implementation: import failure; after implementation: pass.

- [ ] **Step 3: Document commands, I/O and acceptance criteria**

Document environment creation, dependency installation, dataset audit, split generation, one-image inference, benchmark, tests, output schema, fallback warnings and the explicit lack of real 310B verification.

- [ ] **Step 4: Run complete verification**

Run: `python -m pytest -v`

Expected: zero failures.

Run: `python -m tools.audit_dataset datasets_r1_base_train/datasets_r1_base_train`

Expected: 750 images, 750 labels, 2956 boxes, zero fatal errors.

Run: `python -m tools.run_pipeline --config configs/base.yaml --image datasets_r1_base_train/datasets_r1_base_train/ir_r1_base_air_000001.png`

Expected: exit code 0 and JSON containing scene, strategy, detections, total time, FPS and trace ID.

Run: `python -m deployment.benchmark --config configs/base.yaml --manifest datasets/splits/test.json`

Expected: local CPU full-chain sample count, P50/P95 latency and FPS; output must label backend as CPU and not Ascend 310B.

