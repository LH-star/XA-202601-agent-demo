# Contracts v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the reviewed XA-202601 Contracts v1 RFC without changing existing Pipeline or MVP runtime behavior.

**Architecture:** Add versioned immutable types in `common/contracts_v1.py`, structural ports in `common/interfaces.py`, safe JSON conversion in `common/serialization.py`, and 11 Draft 2020-12 schemas. Keep `common/contracts.py` and all runtime modules unchanged until PR2.

**Tech Stack:** Python dataclasses, Enum, typing.Protocol, NumPy, jsonschema Draft 2020-12, pytest.

---

### Task 1: Safe Serialization

**Files:**
- Create: `common/serialization.py`
- Create: `tests/test_serialization_v1.py`

- [ ] Write failing tests for dataclass/Enum/Path/tuple/NumPy-scalar conversion, ndarray rejection, invalid dict keys, non-finite floats, and `allow_nan=False`.
- [ ] Run `python -m pytest -q tests/test_serialization_v1.py`; expect import failure for `common.serialization`.
- [ ] Implement `to_dict(value)` and `dumps_json(value, indent=None)`.
- [ ] Ensure `to_dict` rejects ndarray before recursion, rejects non-string or empty mapping keys, and checks every float with `math.isfinite`.
- [ ] Ensure `dumps_json` calls `json.dumps(to_dict(value), allow_nan=False, ensure_ascii=False, indent=indent)`.
- [ ] Run serializer tests and confirm green.

Required tests include:

```python
def test_to_dict_rejects_ndarray():
    with pytest.raises(ContractError, match="ndarray"):
        to_dict({"image": np.zeros((2, 2))})


@pytest.mark.parametrize("key", [1, ""])
def test_to_dict_rejects_invalid_mapping_keys(key):
    with pytest.raises(ContractError, match="dictionary keys"):
        to_dict({key: 1.0})


def test_dumps_json_rejects_nan():
    with pytest.raises((ContractError, ValueError)):
        dumps_json({"score": float("nan")})
```

### Task 2: Core Contracts

**Files:**
- Create: `common/contracts_v1.py`
- Create: `tests/test_contracts_v1.py`

- [ ] Write failing tests for enums, FrameMeta, ImageInput, warnings, SceneResult, and QualityResult.
- [ ] Verify RED: imports fail because v1 types do not exist.
- [ ] Implement `CONTRACT_VERSION`, validation helpers, SensorType, SceneLabel, Split, and QualityLevel.
- [ ] Implement frozen FrameMeta, ImageInput, SceneResult, and QualityResult.
- [ ] Validate non-empty identifiers, SHA256, positive dimensions, finite unit scores, and ordered unique snake_case warnings.
- [ ] Run focused tests and confirm green.

Core validation API:

```python
CONTRACT_VERSION = "1.0"
WARNING_RE = re.compile(r"^[a-z][a-z0-9_]*$")

def _non_empty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string")


def _finite(name: str, value: float, minimum=None, maximum=None) -> None:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ContractError(f"{name} must be finite")
    if minimum is not None and numeric < minimum:
        raise ContractError(f"{name} must be >= {minimum}")
    if maximum is not None and numeric > maximum:
        raise ContractError(f"{name} must be <= {maximum}")


def _warnings(values: tuple[str, ...]) -> None:
    if len(values) != len(set(values)):
        raise ContractError("warnings must be unique")
    if any(not WARNING_RE.fullmatch(value) for value in values):
        raise ContractError("warnings must use non-empty snake_case codes")
```

### Task 3: Remaining Contracts and Routing Invariants

**Files:**
- Modify: `common/contracts_v1.py`
- Modify: `tests/test_contracts_v1.py`

- [ ] Write failing tests for StrategyResult, DetectionRequest, DetectionResult, both incremental results, both deployment results, and PipelineResult.
- [ ] Verify RED for missing classes and validations.
- [ ] Implement the remaining frozen dataclasses using the exact RFC fields.
- [ ] Store boxes as `tuple[tuple[float, float, float, float], ...]`, scores as tuple[float], and labels as tuple[int].
- [ ] Validate PipelineResult child frame/trace IDs.
- [ ] Validate requested detector equals strategy.detector_id.
- [ ] Validate resolved detector and fallback invariants, including non-empty snake_case fallback_reason when fallback is true.
- [ ] Run contract and serializer tests.

### Task 4: Protocol Boundary

**Files:**
- Create: `common/interfaces.py`
- Create: `tests/test_interfaces.py`

- [ ] Write failing tests with minimal Fake implementations for every RFC Protocol.
- [ ] Verify RED because `common.interfaces` does not exist.
- [ ] Implement runtime-checkable Preprocessor, SceneAnalyzer, QualityEstimator, DecisionEngine, Detector, DetectorRouter, IncrementalSelector, and IncrementalEvaluator.
- [ ] Ensure Detector exposes read-only `detector_id` and consumes DetectionRequest rather than StrategyResult.
- [ ] Ensure Router receives only detector_id.
- [ ] Verify both structural `isinstance` and real Fake calls.

### Task 5: Eleven JSON Schemas

**Files:**
- Create: `schemas/frame_meta.schema.json`
- Create: `schemas/scene_result.schema.json`
- Create: `schemas/quality_result.schema.json`
- Create: `schemas/strategy_result.schema.json`
- Create: `schemas/detection_request.schema.json`
- Create: `schemas/detection_result.schema.json`
- Create: `schemas/incremental_selection_result.schema.json`
- Create: `schemas/incremental_evaluation_result.schema.json`
- Create: `schemas/deployment_timing_result.schema.json`
- Create: `schemas/deployment_benchmark_result.schema.json`
- Create: `schemas/pipeline_result.schema.json`
- Create: `tests/test_json_schemas.py`
- Modify: `requirements.txt`

- [ ] Add `jsonschema>=4.0` and write a failing inventory test requiring exactly 11 business schemas.
- [ ] Verify RED lists missing schemas.
- [ ] Create Draft 2020-12 schemas with stable IDs under `https://xa-202601.local/schemas/`.
- [ ] Require all fields, reject extra fields, constrain warnings, and use minItems/maxItems 4 for boxes.
- [ ] Make PipelineResult reference only online child schemas.
- [ ] Register schema resources with `referencing.Registry` and validate legal samples built from v1 dataclasses.
- [ ] Add invalid samples for NaN, duplicate warnings, unknown fields, malformed boxes, and missing trace IDs.
- [ ] Run schema tests and confirm green.

### Task 6: Documentation Alignment

**Files:**
- Modify: `docs/module_contracts.md`
- Modify: `tests/test_collaboration_docs.py`

- [ ] Add a failing documentation assertion for contract_version, trace_id, DetectionRequest, requested_detector_id, resolved_detector_id, IncrementalSelectionResult, and DeploymentBenchmarkResult.
- [ ] Verify RED from missing terminology or outdated examples.
- [ ] Update target JSON examples and explain PR1 temporary imports versus the PR2 stable `common.contracts` endpoint.
- [ ] Run documentation tests and validate every JSON code block.

### Task 7: PR1 Verification

**Files:** Verify all changed files.

- [ ] Run focused tests:

```powershell
python -m pytest -q tests/test_serialization_v1.py tests/test_contracts_v1.py tests/test_interfaces.py tests/test_json_schemas.py tests/test_collaboration_docs.py
```

- [ ] Run full suite: `python -m pytest -q`.
- [ ] Run `git diff --check` and `git status --short`.
- [ ] Confirm no runtime files under pipeline, scene_understanding, decision, detection, incremental, deployment, or tools/run_demo.py changed.
- [ ] Commit only PR1 files with message `feat: add contracts v1 schema boundary`.
