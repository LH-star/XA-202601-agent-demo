# Sensor Resolver Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Route anonymous IR/SAR images to the correct existing detector using pixels rather than filenames.

**Architecture:** A new binary `sensor_v1` model reuses the grayscale ResNet18 and preprocessing discipline of `scene_v1`. A typed resolver runs as the first V1 Pipeline stage for `sensor=auto`; the controller creates a new working `ImageInput` with only `meta.sensor_type` changed and exposes `SensorResolutionResult` in `PipelineResult`. The existing DecisionEngine and DetectorRouter remain unchanged.

**Tech Stack:** Python 3.11, PyTorch, torchvision ResNet18, NumPy, ONNX Runtime, Contracts v1, pytest.

---

### Task 1: Define the typed sensor result and preprocessing boundary

**Files:**
- Modify: `common/contracts_v1.py`, `common/contracts.py`, `common/interfaces.py`, `pipeline/v1_controller.py`, `pipeline/factory.py`, `schemas/pipeline_result.schema.json`
- Create: `schemas/sensor_resolution_result.schema.json`, `scene_understanding/sensor_model.py`, `scene_understanding/sensor_resolver.py`
- Test: `tests/test_sensor_resolver.py`, `tests/test_pipeline_v1.py`, `tests/test_json_schemas.py`

- [ ] **Step 1: Write failing resolver tests**

```python
def test_resolver_uses_logits_not_filename():
    item = make_image_input(filename="anonymous_001.png", sensor="UNKNOWN")
    resolver = SensorResolver(predict=lambda image: np.array([0.1, 0.9], dtype=np.float32))
    resolved = resolver.resolve(item, trace_id="trace-1")
    assert resolved.sensor_type is SensorType.SAR
    assert resolved.frame_id == item.meta.frame_id
```

- [ ] **Step 2: Run the focused test and verify it fails because the resolver is absent**

Run: `python -m pytest -q tests/test_sensor_resolver.py`

- [ ] **Step 3: Implement minimal binary classifier and resolver**

```python
def build_sensor_model() -> nn.Module:
    return build_scene_model(num_classes=2, input_channels=1)

def resolve(self, item: ImageInput, trace_id: str) -> SensorResolutionResult:
    probabilities = softmax(self.predict(item.image))
    sensor = SensorType.IR if int(np.argmax(probabilities)) == 0 else SensorType.SAR
    return SensorResolutionResult(item.meta.frame_id, trace_id, sensor, confidence, self.model_version, warnings)
```

- [ ] **Step 4: Run the focused test and verify it passes**

Run: `python -m pytest -q tests/test_sensor_resolver.py`

### Task 2: Train and export sensor_v1 from the canonical manifest

**Files:**
- Create: `scene_understanding/sensor_experiment.py`
- Create: `scene_understanding/train_sensor.py`
- Create: `scene_understanding/export_sensor_onnx.py`
- Create: `scene_understanding/configs/sensor_v1.yaml`
- Test: `tests/test_sensor_experiment.py`

- [ ] **Step 1: Write failing split and export contract tests**

```python
def test_sensor_config_requires_canonical_train_and_val_counts():
    config = load_sensor_config(config_path)
    assert config.expected_split_counts == {"train": 540, "val": 104, "test": 106}

def test_sensor_onnx_contract_is_static_binary_grayscale():
    assert spec["inputs"][0]["shape"] == [1, 1, 224, 224]
    assert spec["outputs"][0]["shape"] == [1, 2]
```

- [ ] **Step 2: Run tests and verify expected failure**

Run: `python -m pytest -q tests/test_sensor_experiment.py`

- [ ] **Step 3: Implement canonical-manifest loader, deterministic training, ONNX export and reference tensors**

```python
train_rows = [row for row in rows if row["split"] == "train"]
val_rows = [row for row in rows if row["split"] == "val"]
sensor_to_index = {"IR": 0, "SAR": 1}
```

- [ ] **Step 4: Run focused tests and verify pass**

Run: `python -m pytest -q tests/test_sensor_experiment.py tests/test_sensor_resolver.py`

### Task 3: Integrate `--sensor auto` without changing existing explicit calls

**Files:**
- Modify: `pipeline/ascend_formal.py`
- Modify: `tools/run_ascend_pipeline.py`
- Modify: `tools/benchmark_ascend_pipeline.py`
- Test: `tests/test_ascend_formal_pipeline.py`
- Test: `tests/test_ascend_pipeline_cli.py`

- [ ] **Step 1: Write failing CLI and assembly tests**

```python
def test_auto_sensor_uses_resolver_before_detector_route():
    pipeline = build_ascend_pipeline(..., sensor_resolver=fake_ir_resolver)
    result = pipeline.run(load_ascend_image_input(path, "AUTO"))
    assert result.resolved_detector_id == "det_ir"

def test_explicit_sensor_does_not_require_sensor_model():
    item = load_ascend_image_input(path, "SAR")
    assert item.meta.sensor_type is SensorType.SAR
```

- [ ] **Step 2: Run tests and verify expected failure**

Run: `python -m pytest -q tests/test_ascend_formal_pipeline.py tests/test_ascend_pipeline_cli.py`

- [ ] **Step 3: Add the optional resolver only for AUTO inputs**

```python
if item.meta.sensor_type is SensorType.UNKNOWN:
    if self.sensor_resolver is None:
        raise ConfigError("sensor=auto requires a configured sensor resolver")
    resolution = self.sensor_resolver.resolve(item, trace)
    item = replace_sensor(item, resolution.sensor_type)
```

- [ ] **Step 4: Run focused tests and verify pass**

Run: `python -m pytest -q tests/test_ascend_formal_pipeline.py tests/test_ascend_pipeline_cli.py`

### Task 4: Document model and board handoff boundaries

**Files:**
- Modify: `scene_understanding/README.md`
- Modify: `deployment/README.md`
- Modify: `docs/module_contracts.md`
- Test: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Write a failing documentation assertion**

```python
assert "sensor_v1" in scene_readme
assert "文件名" in scene_readme
assert "sensor=auto" in deployment_readme
```

- [ ] **Step 2: Run the documentation test and verify expected failure**

Run: `python -m pytest -q tests/test_collaboration_docs.py`

- [ ] **Step 3: Document that training manifest labels are allowed but inference reads pixels only**

- [ ] **Step 4: Run documentation tests and verify pass**

Run: `python -m pytest -q tests/test_collaboration_docs.py`

### Task 5: Final verification

- [ ] **Step 1: Run all tests**

Run: `python -m pytest -q`

- [ ] **Step 2: Check the diff**

Run: `git diff --check`
