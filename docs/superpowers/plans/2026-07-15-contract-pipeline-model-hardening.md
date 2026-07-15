# Contract Pipeline and Model Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align runtime Contracts v1 with JSON Schema, enforce complete frame identity, expose all pipeline warnings, and make registered and emitted model versions unambiguous.

**Architecture:** Tighten validation at the shared contract boundary, keep orchestration invariants inside `V1Pipeline`, and require traceability metadata at registry and detector construction time. Existing public imports and Protocol signatures stay unchanged.

**Tech Stack:** Python 3.10+, dataclasses, NumPy, PyYAML, jsonschema, pytest.

---

## File Map

- Modify `common/contracts_v1.py`: reject non-numeric coercible values.
- Modify `pipeline/v1_controller.py`: full metadata equality and warning aggregation.
- Modify `pipeline/model_registry.py`: version/reproduction fields and strict key validation.
- Modify `detection/yolo_backend.py`: explicit detector model version.
- Modify `configs/model_registry.example.yaml`: complete example metadata.
- Test in `tests/test_contracts_v1.py`, `tests/test_json_schemas.py`, `tests/test_pipeline_v1.py`, `tests/test_model_registry.py`, and `tests/test_yolo_backend.py`.

### Task 1: Make finite-number validation type-safe

**Files:**
- Modify: `common/contracts_v1.py:56-70`
- Test: `tests/test_contracts_v1.py`
- Test: `tests/test_json_schemas.py`

- [ ] **Step 1: Write failing numeric-type tests**

Add:

```python
@pytest.mark.parametrize("value", ["0.5", Decimal("0.5"), object()])
def test_contracts_reject_float_coercible_non_json_numbers(value):
    with pytest.raises(ContractError, match="scene_confidence must be numeric"):
        SceneResult(
            frame_id="ir_air_000001",
            trace_id="trace-1",
            scene_label=SceneLabel.AIR,
            sensor_type=SensorType.IR,
            scene_confidence=value,
            model_version="scene-v1",
        )


@pytest.mark.parametrize("value", [0, 1, 0.5, np.float32(0.5), np.int64(1)])
def test_contracts_accept_json_numeric_types(value):
    result = SceneResult(
        frame_id="ir_air_000001",
        trace_id="trace-1",
        scene_label=SceneLabel.AIR,
        sensor_type=SensorType.IR,
        scene_confidence=value,
        model_version="scene-v1",
    )
    assert 0.0 <= float(result.scene_confidence) <= 1.0
```

Import `Decimal` from `decimal`; retain the existing `pytest`, NumPy, contract, enum, and `ContractError` imports.

- [ ] **Step 2: Run the focused test and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_contracts_v1.py -k "coercible_non_json or json_numeric"
```

Expected: FAIL because strings and `Decimal` currently pass through `float(value)`.

- [ ] **Step 3: Implement strict numeric validation**

Replace the start of `_finite()` with:

```python
valid_numeric_types = (int, float, np.integer, np.floating)
if isinstance(value, bool) or not isinstance(value, valid_numeric_types):
    raise ContractError(f"{name} must be numeric")
numeric = float(value)
```

Keep the existing finite and range checks. This rejects complex NumPy values, strings, Decimal, and arbitrary coercible objects while retaining standard and NumPy real scalars.

- [ ] **Step 4: Add a contract-to-schema regression**

Construct representative contracts using `np.float32`, serialize them with `to_dict()`, and validate the output with the existing schema registry. The test must assert the serialized value is a JSON number, not a string.

- [ ] **Step 5: Run contract and schema tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py tests/test_serialization_v1.py
```

Expected: all selected tests PASS.

- [ ] **Step 6: Commit contract validation**

```powershell
git add common/contracts_v1.py tests/test_contracts_v1.py tests/test_json_schemas.py
git commit -m "fix: align numeric contracts with schemas"
```

### Task 2: Enforce full preprocessing identity

**Files:**
- Modify: `pipeline/v1_controller.py:66-75`
- Test: `tests/test_pipeline_v1.py`

- [ ] **Step 1: Write a parameterized failing identity test**

Add a reusable preprocessor and cover every currently unchecked field:

```python
class MetaReplacingPreprocessor:
    def __init__(self, **changes) -> None:
        self.changes = changes

    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        return ImageInput(replace(item.meta, **self.changes), item.image)


@pytest.mark.parametrize(
    "changes",
    [
        {"label_path": Path("changed.txt")},
        {"scene_label": SceneLabel.SEA},
        {"width": 320},
        {"height": 256},
        {"sha256": "b" * 64},
        {"process_version": "changed"},
    ],
)
def test_v1_pipeline_rejects_every_frame_meta_change(changes):
    pipeline = make_recording_pipeline(preprocessor=MetaReplacingPreprocessor(**changes))
    with pytest.raises(ContractError, match="preserve FrameMeta identity"):
        pipeline.run(make_item(), trace_id="trace-identity")
```

Import `replace` from `dataclasses` and retain the existing `Path`, `pytest`, contract, and enum imports. Refactor the existing fixture construction into `make_recording_pipeline()` so the test does not duplicate the full component list.

- [ ] **Step 2: Run the test and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline_v1.py -k "every_frame_meta_change"
```

Expected: FAIL because the current comparison ignores these fields.

- [ ] **Step 3: Compare the complete dataclass value**

Replace `_assert_preprocess_identity()` with:

```python
@staticmethod
def _assert_preprocess_identity(original: ImageInput, processed: ImageInput) -> None:
    if processed.meta != original.meta:
        raise ContractError("preprocessor must preserve FrameMeta identity")
```

- [ ] **Step 4: Run Pipeline tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline_v1.py tests/test_pipeline_factory.py
```

Expected: all selected tests PASS.

- [ ] **Step 5: Commit identity enforcement**

```powershell
git add pipeline/v1_controller.py tests/test_pipeline_v1.py
git commit -m "fix: preserve complete frame metadata"
```

### Task 3: Aggregate Pipeline warnings in stable order

**Files:**
- Modify: `pipeline/v1_controller.py:178-212`
- Test: `tests/test_pipeline_v1.py`

- [ ] **Step 1: Write a failing warning aggregation test**

Make the recording components emit overlapping warnings and assert ordered deduplication:

```python
def test_v1_pipeline_aggregates_warnings_in_stage_order():
    pipeline = build_v1_demo_pipeline(class_count=4)
    meta = replace(
        make_item().meta,
        sensor_type=SensorType.UNKNOWN,
        scene_label=SceneLabel.UNKNOWN,
        image_path=Path("mystery.png"),
    )
    item = ImageInput(meta, np.zeros((512, 640), dtype=np.uint8))

    result = pipeline.run(item, trace_id="trace-warnings")

    assert result.warnings == (
        "unknown_scene",
        "quality_baseline",
        "reference_detector",
        "incremental_selection_only",
    )
```

Add a fallback case asserting the fallback warning is appended after nested module warnings and duplicate `unknown_scene` appears only once.

- [ ] **Step 2: Run the test and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline_v1.py -k "aggregates_warnings"
```

Expected: FAIL because top-level warnings currently contain only a Pipeline fallback warning.

- [ ] **Step 3: Implement ordered warning merging**

Add:

```python
@staticmethod
def _merge_warnings(*groups: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(code for group in groups for code in group))
```

After `timing` is built, compute:

```python
pipeline_warnings = (warning,) if warning is not None else ()
warnings = self._merge_warnings(
    scene.warnings,
    quality.warnings,
    strategy.warnings,
    detections.warnings,
    selection.warnings,
    timing.warnings,
    pipeline_warnings,
)
```

Pass `warnings` to `PipelineResult`.

- [ ] **Step 4: Run Pipeline and CLI tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline_v1.py tests/test_pipeline_v1_cli.py tests/test_demo_cli.py
```

Expected: all selected tests PASS after updating any assertions that intentionally observe the richer top-level warnings.

- [ ] **Step 5: Commit warning aggregation**

```powershell
git add pipeline/v1_controller.py tests/test_pipeline_v1.py
git commit -m "fix: aggregate pipeline warnings"
```

### Task 4: Require registry traceability fields and reject unknown keys

**Files:**
- Modify: `pipeline/model_registry.py:38-104`
- Modify: `configs/model_registry.example.yaml`
- Test: `tests/test_model_registry.py`

- [ ] **Step 1: Write failing registry tests**

```python
def test_example_registry_includes_traceability_metadata():
    registry = load_model_registry(ROOT / "configs/model_registry.example.yaml")
    model = registry.get("det_ir_v1")
    assert model.version == "1.0.0"
    assert "python" in model.reproduce_command


@pytest.mark.parametrize("missing", ["version", "reproduce_command"])
def test_model_registry_requires_traceability_fields(tmp_path: Path, missing: str):
    values = valid_model_values()
    values.pop(missing)
    path = write_registry(tmp_path, [values])
    with pytest.raises(ConfigError, match=missing):
        load_model_registry(path)


def test_model_registry_rejects_unknown_fields(tmp_path: Path):
    values = valid_model_values()
    values["verison"] = "typo"
    path = write_registry(tmp_path, [values])
    with pytest.raises(ConfigError, match="unknown model fields.*verison"):
        load_model_registry(path)
```

Add `valid_model_values()` and `write_registry()` helpers to keep all registry tests complete and concise. `valid_model_values()` must include every required old field plus `version` and `reproduce_command`. Refactor every existing inline YAML fixture to use these helpers (or add both new fields directly), so duplicate-ID, absolute-path, checksum, and input-size tests continue to reach their intended assertion after the parser becomes stricter. Retain/import `ConfigError` explicitly.

- [ ] **Step 2: Run registry tests and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_model_registry.py
```

Expected: FAIL because `ModelArtifact` has no `version`/`reproduce_command` and unknown keys are ignored.

- [ ] **Step 3: Extend `ModelArtifact` and strict parsing**

Add fields:

```python
version: str
reproduce_command: str
```

At the start of `_parse_model()` define:

```python
allowed_fields = {
    "model_id", "version", "owner", "module", "backend", "artifact_path",
    "dataset_version", "reproduce_command", "sha256", "input_size",
    "config_path", "metrics_path",
}
unknown_fields = set(raw) - allowed_fields
if unknown_fields:
    raise ConfigError(f"unknown model fields: {sorted(unknown_fields)}")
```

Parse both new values with `_required_text()` and pass them into `ModelArtifact`.

- [ ] **Step 4: Update the example registry**

For each example entry add a stable semantic version and a concrete module command, for example:

```yaml
version: "1.0.0"
reproduce_command: >-
  python -m tools.run_pipeline_v1 --image D:/path/to/sample.png --class-count 4
```

Keep `sha256` absent because the example artifacts are documented placeholders rather than finalized weights.

- [ ] **Step 5: Run registry and documentation tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_model_registry.py tests/test_collaboration_docs.py
```

Expected: all selected tests PASS.

- [ ] **Step 6: Commit registry traceability**

```powershell
git add pipeline/model_registry.py configs/model_registry.example.yaml tests/test_model_registry.py
git commit -m "fix: require model traceability metadata"
```

### Task 5: Require explicit YOLO model versions

**Files:**
- Modify: `detection/yolo_backend.py:20-86`
- Test: `tests/test_yolo_backend.py`

- [ ] **Step 1: Write failing version tests**

Update the existing constructor call with `model_version="det-ir-test-v1"`, then add:

```python
def test_yolo_backend_uses_explicit_model_version(tmp_path: Path):
    detector = YoloDetector(
        tmp_path / "det_ir_v1" / "model.pt",
        detector_id="det_ir",
        model_version="det-ir-v1.2.0",
        model=FakeModel(),
    )
    result = detector.detect(make_item(tmp_path), make_request())
    assert result.model_version == "det-ir-v1.2.0"


@pytest.mark.parametrize("value", ["", "   "])
def test_yolo_backend_rejects_empty_model_version(tmp_path: Path, value: str):
    with pytest.raises(ConfigError, match="model_version"):
        YoloDetector(tmp_path / "model.pt", model_version=value, model=FakeModel())
```

Refactor the existing item/request construction into `make_item()` and `make_request()` helpers, and import `ConfigError` from `common.errors` explicitly.

- [ ] **Step 2: Run YOLO tests and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_yolo_backend.py
```

Expected: FAIL because the constructor has no explicit version argument and results use `weights.stem`.

- [ ] **Step 3: Add the required constructor parameter**

Change the signature and initialization:

```python
def __init__(
    self,
    weights: str | Path,
    *,
    model_version: str,
    detector_id: str = "yolo",
    device: str = "cpu",
    model: Any | None = None,
) -> None:
    if not isinstance(model_version, str) or not model_version.strip():
        raise ConfigError("model_version must be a non-empty string")
    self.model_version = model_version.strip()
```

Return `model_version=self.model_version` in `DetectionResult`.

- [ ] **Step 4: Find and update every constructor call**

Run:

```powershell
rg -n "YoloDetector\(" . -g "*.py"
```

Update every call with an explicit stable version; no call may derive it from a filename.

- [ ] **Step 5: Run detector and integration tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_yolo_backend.py tests/test_pipeline_v1.py tests/test_pipeline_factory.py
```

Expected: all selected tests PASS.

- [ ] **Step 6: Commit explicit YOLO versions**

```powershell
git add detection/yolo_backend.py tests/test_yolo_backend.py
git commit -m "fix: require explicit detector model versions"
```
