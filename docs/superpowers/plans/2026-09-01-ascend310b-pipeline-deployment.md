# Ascend 310B4 Formal Pipeline Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the repository's formal IR/SAR Pipeline on the CP-Std-AI board with Scene, Decision, and the selected Detector executing through verified OM models on the Ascend 310B4 NPU.

**Architecture:** Preserve Contracts v1 and `V1Pipeline`, introduce a lazy-imported AscendCL runtime below runtime-agnostic model adapters, and add a separate `build_ascend_pipeline` assembly that verifies OM artifacts before loading them. Conversion, parity, packaging, and benchmarking remain explicit audited stages; CPU ONNX stays the frozen reference and is never a silent board fallback.

**Tech Stack:** Python 3.10+, NumPy, Pillow, OpenCV, PyYAML, pytest, CANN ATC, Python AscendCL (`acl`), SSH/SCP, existing Contracts v1 and JSON schemas.

**Source Design:** `docs/superpowers/specs/2026-09-01-ascend310b-pipeline-deployment-design.md`

---

## File Map

**Create**

- `deployment/ascend/environment.py` — read-only board and Toolkit probes.
- `tools/audit_ascend_environment.py` — JSON CLI for environment evidence.
- `scene_understanding/numpy_preprocessing.py` — Torch-free Scene input construction.
- `decision/features.py` — shared pure feature values and NumPy feature construction.
- `deployment/ascend/acl_bindings.py` — narrow wrapper around the installed Python `acl` API.
- `deployment/ascend/runtime.py` — deterministic OM model/session lifecycle and tensor validation.
- `deployment/ascend/scene_adapter.py` — OM-backed `SceneAnalyzer`.
- `deployment/ascend/decision_adapter.py` — OM-backed `DecisionEngine`.
- `deployment/ascend/detector_adapter.py` — OM-backed YOLO `Detector` using existing host postprocessing.
- `deployment/ascend/lazy_detector.py` — defer IR/SAR OM loading until a detector is selected.
- `pipeline/ascend_formal.py` — verified Ascend formal assembly.
- `tools/run_ascend_pipeline.py` — board CLI for one IR/SAR frame.
- `deployment/ascend/parity.py` — raw tensor and final Pipeline comparison.
- `tools/check_ascend_parity.py` — parity-report CLI.
- `tools/package_ascend_deployment.py` — reproducible transfer package and SHA256 manifest.
- `deployment/ascend/device_benchmark.py` — warmup, repeated timing, device telemetry, and benchmark result.
- `tools/benchmark_ascend_pipeline.py` — board benchmark CLI.
- `tests/test_ascend_environment.py`
- `tests/test_numpy_deployment_preprocessing.py`
- `tests/test_ascend_conversion_report.py`
- `tests/test_ascend_runtime.py`
- `tests/test_ascend_adapters.py`
- `tests/test_ascend_formal_pipeline.py`
- `tests/test_ascend_pipeline_cli.py`
- `tests/test_ascend_parity.py`
- `tests/test_ascend_package.py`
- `tests/test_ascend_device_benchmark.py`

**Modify**

- `decision/model.py` — build Torch features from shared pure values.
- `decision/onnx_adapter.py` — consume shared NumPy features without importing Torch at inference time.
- `scene_understanding/onnx_adapter.py` — consume the shared Torch-free evaluation input.
- `detection/onnx_backend.py` — extract runtime-neutral YOLO output decoding for reuse.
- `deployment/ascend/convert_atc.py` — require a real OM after successful ATC and record tool/OM evidence.
- `pipeline/model_registry.py` — accept and validate optional Ascend artifact provenance fields.
- `configs/model_registry.yaml` — add four real OM entries only after conversion reports exist.
- `deployment/README.md` — document actual conversion, board execution, and evidence commands.
- `README.md` — add the verified Ascend entry point only after device acceptance passes.

## Task 1: Establish a Clean Baseline and Board Inventory

**Files:**

- Create: `deployment/ascend/environment.py`
- Create: `tools/audit_ascend_environment.py`
- Test: `tests/test_ascend_environment.py`

- [ ] **Step 1: Record the current repository baseline**

Run on Windows from the repository root:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
git status --short
```

Expected: the test suite exits `0`; the existing untracked ZIP and review files remain visible and untouched.

- [ ] **Step 2: Write failing environment-probe tests**

Add tests that inject a fake command runner and assert that inventory is read-only, preserves every command result, distinguishes required from optional capabilities, and never reports a missing `atc` or `acl` import as present:

```python
def test_inventory_reports_board_identity_without_mutation():
    responses = {
        ("uname", "-m"): (0, "aarch64\n", ""),
        ("python3", "--version"): (0, "Python 3.10.12\n", ""),
        ("npu-smi", "info"): (0, "310B4 Health OK\n", ""),
        ("atc", "--version"): (127, "", "not found"),
    }
    report = collect_environment(run=FakeRunner(responses))
    assert report["architecture"] == "aarch64"
    assert report["npu_available"] is True
    assert report["atc_available"] is False
    assert all(item["mutating"] is False for item in report["probes"])


def test_inventory_requires_supported_python_and_310b4():
    report = collect_environment(run=FakeRunner.minimal(architecture="x86_64"))
    assert report["ready_for_board_runtime"] is False
    assert "architecture_not_aarch64" in report["blocking_reasons"]
```

- [ ] **Step 3: Run the tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_environment.py -q
```

Expected: collection or import fails because `deployment.ascend.environment` does not exist.

- [ ] **Step 4: Implement the read-only inventory module**

Use a fixed probe table and `subprocess.run(..., shell=False, check=False)`. Do not invoke package managers, installers, firmware tools, reboot, or write to `/usr/local`.

```python
@dataclass(frozen=True, slots=True)
class ProbeResult:
    name: str
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    mutating: bool = False


PROBES = (
    ("architecture", ("uname", "-m")),
    ("kernel", ("uname", "-a")),
    ("os_release", ("cat", "/etc/os-release")),
    ("python", ("python3", "--version")),
    ("disk", ("df", "-h", "/")),
    ("clock", ("date", "--iso-8601=seconds")),
    ("npu", ("npu-smi", "info")),
    ("npu_health", ("npu-smi", "info", "-t", "health", "-i", "0")),
    ("atc", ("atc", "--version")),
    ("cann_tree", ("find", "/usr/local/Ascend", "-maxdepth", "3", "-type", "f", "-name", "ascend_toolkit_install.info")),
    ("acl_import", ("python3", "-c", "import acl; print(acl.__file__)")),
    ("numpy_import", ("python3", "-c", "import numpy; print(numpy.__version__)")),
    ("pillow_import", ("python3", "-c", "import PIL; print(PIL.__version__)")),
    ("opencv_import", ("python3", "-c", "import cv2; print(cv2.__version__)")),
)
```

`collect_environment()` must derive `architecture`, `npu_available`, `npu_health_ok`, `atc_available`, `acl_available`, `python_supported`, `ready_for_board_runtime`, and a stable tuple of `blocking_reasons`. Python is supported only at `>=3.10`; board runtime readiness requires `aarch64`, Python support, NPU health, `acl`, NumPy, Pillow, and OpenCV. ATC remains a separate conversion capability.

- [ ] **Step 5: Add the JSON CLI**

`tools.audit_ascend_environment` accepts `--output`; it prints standards-compliant JSON and writes the same payload when requested. Exit `0` when inventory completes, even if capabilities are missing; exit `2` only when probes cannot be executed at all.

Run locally with a test double and on the board later as:

```bash
python3 -m tools.audit_ascend_environment \
  --output artifacts/deployment/ascend310b4/environment.json
```

- [ ] **Step 6: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_environment.py tests/test_tool_entrypoints.py -q
git diff --check
git add deployment/ascend/environment.py tools/audit_ascend_environment.py tests/test_ascend_environment.py
git commit -m "feat: add read-only Ascend environment audit"
```

Expected: tests pass; the commit contains only the three listed files.

## Task 2: Remove Torch from Board-Side Input Construction

**Files:**

- Create: `scene_understanding/numpy_preprocessing.py`
- Create: `decision/features.py`
- Modify: `scene_understanding/onnx_adapter.py`
- Modify: `decision/model.py`
- Modify: `decision/onnx_adapter.py`
- Test: `tests/test_numpy_deployment_preprocessing.py`
- Test: `tests/test_decision_model.py`

- [ ] **Step 1: Write failing equivalence tests**

Use deterministic grayscale and RGB arrays. Compare the new Scene NumPy input with the current TorchVision evaluation transform, and compare pure Decision values with `build_decision_features()`:

```python
def test_scene_numpy_preprocessing_matches_frozen_torch_transform():
    image = np.arange(64 * 80, dtype=np.uint8).reshape(64, 80)
    expected = (
        build_scene_evaluation_transform()(Image.fromarray(image))
        .unsqueeze(0).numpy()
    )
    actual = scene_to_nchw_float32(image)
    assert actual.shape == (1, 1, 224, 224)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_decision_numpy_features_match_torch_features(scene_result, quality_result):
    expected = build_decision_features(scene_result, quality_result).unsqueeze(0).numpy()
    actual = build_decision_features_numpy(scene_result, quality_result)
    np.testing.assert_array_equal(actual, expected)
```

Also assert that mismatched frame/trace identities raise the existing `DecisionModelError`.

- [ ] **Step 2: Run the tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_numpy_deployment_preprocessing.py -q
```

Expected: imports fail for the two new modules.

- [ ] **Step 3: Implement Torch-free Scene preprocessing**

Implement `scene_to_nchw_float32(image)` with Pillow grayscale conversion, bilinear resize to `(224, 224)`, division by `255`, and normalization `(x - 0.5) / 0.5`. Return a contiguous `float32` array with shape `(1, 1, 224, 224)` and reject empty/non-finite or unsupported arrays.

```python
def scene_to_nchw_float32(image: object) -> np.ndarray:
    value = np.asarray(image)
    if value.size == 0 or value.ndim not in (2, 3):
        raise ConfigError("scene image must be a non-empty HxW or HxWxC array")
    pil = Image.fromarray(value).convert("L")
    resized = pil.resize((224, 224), resample=Image.Resampling.BILINEAR)
    normalized = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(normalized[None, None, :, :])
```

If this differs from TorchVision on the deterministic test, characterize the interpolation difference before changing tolerance; the frozen `reference_input.npy` remains the final authority.

- [ ] **Step 4: Implement shared Decision feature values**

Move labels/constants and identity validation into `decision/features.py`:

```python
def build_decision_feature_values(
    scene: SceneResult,
    quality: QualityResult,
) -> tuple[float, ...]:
    if scene.frame_id != quality.frame_id:
        raise DecisionModelError("scene and quality frame_id must match")
    if scene.trace_id != quality.trace_id:
        raise DecisionModelError("scene and quality trace_id must match")
    values = [0.0] * DECISION_FEATURE_DIM
    if scene.scene_label in SCENE_LABELS:
        values[SCENE_LABELS.index(scene.scene_label)] = 1.0
    sensor_offset = len(SCENE_LABELS)
    values[sensor_offset + SENSOR_TYPES.index(scene.sensor_type)] = 1.0
    values[-4:] = (
        quality.blur_score,
        quality.contrast_score,
        quality.noise_score,
        quality.brightness_score,
    )
    return tuple(values)


def build_decision_features_numpy(
    scene: SceneResult,
    quality: QualityResult,
) -> np.ndarray:
    return np.asarray(
        [build_decision_feature_values(scene, quality)],
        dtype=np.float32,
    )
```

Keep `decision.model.build_decision_features()` public and backward compatible by wrapping the same tuple with `torch.tensor`. Change `OnnxDecisionEngine` to use the NumPy function. Change `OnnxSceneAnalyzer` to use `scene_to_nchw_float32`.

- [ ] **Step 5: Verify frozen reference inputs**

Add checks that the new code can reproduce the registered reference shapes and finite-value constraints. For the exact source image used to export a model, require the existing spec tolerance; do not regenerate or overwrite reference arrays.

- [ ] **Step 6: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_numpy_deployment_preprocessing.py tests/test_scene_model.py tests/test_decision_model.py tests/test_formal_pipeline.py -q
git diff --check
git add scene_understanding/numpy_preprocessing.py scene_understanding/onnx_adapter.py decision/features.py decision/model.py decision/onnx_adapter.py tests/test_numpy_deployment_preprocessing.py tests/test_decision_model.py
git commit -m "refactor: share Torch-free deployment preprocessing"
```

Expected: all named tests pass and CPU formal behavior is unchanged.

## Task 3: Make ATC Execution Produce Auditable OM Evidence

**Files:**

- Modify: `deployment/ascend/convert_atc.py`
- Test: `tests/test_ascend_command_builder.py`
- Create: `tests/test_ascend_conversion_report.py`

- [ ] **Step 1: Write failing conversion-evidence tests**

Inject a command runner so tests do not require ATC. Cover success, nonzero ATC exit, and “ATC returned zero but no `.om` exists”:

```python
def test_execute_requires_om_and_records_hash(tmp_path):
    om_path = tmp_path / "artifacts/models/deployment/scene_v1/model.om"
    runner = FakeAtcRunner(returncode=0, om_bytes=b"real-om")
    report = execute_conversion(spec, output_prefix=om_path.with_suffix(""), run=runner)
    assert report["status"] == "pass"
    assert report["om_path"].endswith("model.om")
    assert report["om_sha256"] == hashlib.sha256(b"real-om").hexdigest()
    assert report["atc_version"] == runner.version


def test_zero_exit_without_om_is_failure(tmp_path):
    report = execute_conversion(spec, output_prefix=tmp_path / "model", run=FakeAtcRunner(0))
    assert report["status"] == "fail"
    assert report["error"] == "atc_succeeded_without_om"
```

- [ ] **Step 2: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_command_builder.py tests/test_ascend_conversion_report.py -q
```

Expected: the new `execute_conversion` behavior is absent.

- [ ] **Step 3: Extract deterministic conversion execution**

Keep `build_atc_command()` unchanged. Add an injectable `execute_conversion()` that:

- runs `atc --version` and the exact generated command with `shell=False`;
- requires `<output_prefix>.om` after return code `0`;
- calculates source ONNX and OM SHA256 values;
- records spec path, model identity, input/output schema, ATC version, SoC, command array, command text, stdout, stderr, return code, UTC timestamp, OM path, and OM size;
- marks a report `pass` only when the command succeeds and the OM exists;
- writes JSON atomically through a temporary sibling file and `Path.replace()`.

- [ ] **Step 4: Add target-SoC discovery gate**

The conversion CLI continues to require explicit `--soc-version`. Before real conversion, run in the selected Linux Toolkit environment:

```bash
atc --version
atc --help | grep -A 3 soc_version
```

Then run the existing preflight for all four specs without `--execute`. The value must be one supported by that installed ATC and correspond to the board's reported 310B4; do not reuse the unit-test value `Ascend310B1` automatically.

Once the installed ATC explicitly accepts the board value, set the task-specific shell variable for the conversion session:

```bash
export ASCEND_PIPELINE_SOC_VERSION=Ascend310B4
```

If that exact value is rejected, stop and retain the ATC output as a blocking environment result; do not substitute another SoC name merely to make conversion proceed.

- [ ] **Step 5: Verify one-model conversion before batch conversion**

Use `decision_v1` first because its input/output is smallest:

```bash
python3 -m deployment.ascend.convert_atc \
  --spec deployment/specs/decision_v1.yaml \
  --soc-version "$ASCEND_PIPELINE_SOC_VERSION" \
  --repository-root . \
  --output-prefix artifacts/models/deployment/ascend310b4/decision_v1/model \
  --report artifacts/deployment/ascend310b4/decision_v1/atc_report.json \
  --cann-version "$(atc --version | head -n 1)" \
  --execute
```

Expected: exit `0`, report status `pass`, and a nonempty `model.om` with recorded SHA256. If it fails, stop conversion work and preserve the report; do not convert the other models.

- [ ] **Step 6: Verify and commit code changes**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_command_builder.py tests/test_ascend_conversion_report.py -q
git diff --check
git add deployment/ascend/convert_atc.py tests/test_ascend_command_builder.py tests/test_ascend_conversion_report.py
git commit -m "feat: record verified ATC conversion evidence"
```

Do not commit generated ONNX, OM, report, or Toolkit files.

## Task 4: Implement the AscendCL Binding Boundary and Model Session

**Files:**

- Create: `deployment/ascend/acl_bindings.py`
- Create: `deployment/ascend/runtime.py`
- Create: `tests/test_ascend_runtime.py`

- [ ] **Step 1: Capture the installed ACL API before coding the concrete binding**

Run on the board and save output beside the environment report:

```bash
python3 - <<'PY'
import acl
for name in ("init", "finalize", "rt", "mdl", "util"):
    value = getattr(acl, name, None)
    print(name, type(value), sorted(item for item in dir(value) if not item.startswith("_"))[:200])
PY
```

Expected: `acl`, `acl.rt`, `acl.mdl`, and `acl.util` are importable. If not, Task 4 is blocked by the environment gate; do not invent a different runtime or install an unverified wheel.

- [ ] **Step 2: Write failing lifecycle and tensor tests**

Define a `FakeAclBindings` at the high-level boundary. Tests must assert exact call ordering and cleanup after failures:

```python
def test_session_runs_one_finite_tensor_and_returns_timed_outputs(tmp_path):
    bindings = FakeAclBindings(
        inputs=(TensorSpec("features", (1, 11), np.dtype(np.float32)),),
        outputs=(TensorSpec("logits", (1, 2), np.dtype(np.float32)),),
        output_values=(np.asarray([[0.1, 0.9]], dtype=np.float32),),
    )
    with AscendModelSession(tmp_path / "model.om", bindings=bindings) as session:
        outputs = session.run(np.zeros((1, 11), dtype=np.float32))
    assert outputs[0].shape == (1, 2)
    assert bindings.calls == EXPECTED_SUCCESS_CALLS
    assert session.last_timing.execute_ms >= 0.0


@pytest.mark.parametrize("failure", ("load", "allocate", "copy_h2d", "execute", "copy_d2h"))
def test_session_releases_every_acquired_resource_after_failure(tmp_path, failure):
    bindings = FakeAclBindings(fail_at=failure)
    with pytest.raises(BackendUnavailable):
        with AscendModelSession(tmp_path / "model.om", bindings=bindings) as session:
            session.run(np.zeros((1, 11), dtype=np.float32))
    assert bindings.live_resources == set()
```

Also test wrong dtype, wrong rank, wrong fixed dimension, multiple inputs, non-finite input, non-finite output, double close, run-after-close, and missing OM.

- [ ] **Step 3: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_runtime.py -q
```

Expected: imports fail because the runtime modules do not exist.

- [ ] **Step 4: Define the narrow binding protocol**

The runtime must not depend directly on every raw `acl` function. Define immutable tensor and timing types plus a high-level binding protocol:

```python
@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype


@dataclass(frozen=True, slots=True)
class AscendRunTiming:
    h2d_ms: float
    execute_ms: float
    d2h_ms: float
    total_ms: float


class AclBindings(Protocol):
    def initialize(self, device_id: int) -> object:
        raise NotImplementedError

    def finalize(self, runtime: object) -> None:
        raise NotImplementedError

    def load_model(self, runtime: object, path: Path) -> object:
        raise NotImplementedError

    def unload_model(self, model: object) -> None:
        raise NotImplementedError

    def input_specs(self, model: object) -> tuple[TensorSpec, ...]:
        raise NotImplementedError

    def output_specs(self, model: object) -> tuple[TensorSpec, ...]:
        raise NotImplementedError

    def execute(
        self,
        model: object,
        value: np.ndarray,
    ) -> tuple[tuple[np.ndarray, ...], AscendRunTiming]:
        raise NotImplementedError
```

- [ ] **Step 5: Implement `PythonAclBindings` from the captured API**

Map the installed API to the protocol using `acl.init`, device/context creation, `acl.mdl.load_from_file`, model descriptors, datasets, data buffers, `acl.rt.malloc`, `acl.rt.memcpy`, `acl.mdl.execute`, and symmetric cleanup. Centralize return-code checking:

```python
def _expect_ok(operation: str, result: int) -> None:
    if result != 0:
        raise BackendUnavailable(f"{operation} failed with ACL status {result}")
```

Use `acl.util.numpy_to_ptr` for host arrays, `ACL_MEMCPY_HOST_TO_DEVICE` and `ACL_MEMCPY_DEVICE_TO_HOST` for transfers, and the installed descriptor calls for names, dimensions, and data types. Support only static, single-input, float32 models in this version. Reject any descriptor outside that boundary before allocating inference buffers.

- [ ] **Step 6: Implement `AscendModelSession`**

The session owns runtime/model lifecycle, validates an exact contiguous `float32` input, calls the binding once, verifies one or more finite outputs against descriptors, records `last_timing`, and provides idempotent `close()` plus context-manager methods. Wrap known ACL failures as `BackendUnavailable` during construction and `RecoverableModelError` during inference.

- [ ] **Step 7: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_runtime.py -q
git diff --check
git add deployment/ascend/acl_bindings.py deployment/ascend/runtime.py tests/test_ascend_runtime.py
git commit -m "feat: add deterministic AscendCL model session"
```

Expected: all fake-boundary tests pass on Windows without importing `acl` at module import time.

## Task 5: Add OM-Backed Scene, Decision, and YOLO Adapters

**Files:**

- Modify: `detection/onnx_backend.py`
- Create: `deployment/ascend/scene_adapter.py`
- Create: `deployment/ascend/decision_adapter.py`
- Create: `deployment/ascend/detector_adapter.py`
- Create: `deployment/ascend/lazy_detector.py`
- Create: `tests/test_ascend_adapters.py`

- [ ] **Step 1: Write failing adapter tests using runtime doubles**

Cover successful typed results, exact model identity, malformed output, non-finite output, unknown sensor behavior, host NMS exactly once, coordinate restoration, and lazy loading:

```python
def test_ascend_scene_adapter_returns_contract(item):
    runtime = RuntimeDouble(np.asarray([[0.0, 3.0, 1.0, -1.0]], dtype=np.float32))
    result = AscendSceneAnalyzer(Path("scene.om"), model_version="scene_v1@1.0.0", runtime=runtime).analyze(item, "trace")
    assert result.scene_label is SceneLabel.SEA
    assert result.model_version == "scene_v1@1.0.0"


def test_lazy_detector_does_not_load_unselected_model(item, request):
    created = []
    detector = LazyDetector("det_sar", lambda: created.append("load") or DetectorDouble("det_sar"))
    assert created == []
    detector.detect(item, request)
    detector.detect(item, request)
    assert created == ["load"]
```

- [ ] **Step 2: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_adapters.py -q
```

Expected: the Ascend adapters are missing.

- [ ] **Step 3: Extract runtime-neutral YOLO postprocessing**

Move `_letterbox_geometry`, `_iou_against`, `_class_aware_nms`, raw-output validation/decoding, and coordinate restoration into reusable module-level functions in `detection/onnx_backend.py` without changing results. Keep `OnnxYoloDetector` public and make it call the extracted functions. Verify existing ONNX tests before adding the Ascend detector.

- [ ] **Step 4: Implement Scene and Decision adapters**

Both adapters accept an injected runtime for tests and otherwise construct `AscendModelSession`. Scene uses `scene_to_nchw_float32`; Decision uses `build_decision_features_numpy`. Match the current ONNX output rules exactly:

```python
class AscendSceneAnalyzer:
    def analyze(self, item: ImageInput, trace_id: str) -> SceneResult:
        logits = np.asarray(
            self.runtime.run(scene_to_nchw_float32(item.image))[0],
            dtype=np.float32,
        )
        if logits.shape != (1, len(_SCENE_LABELS)) or not np.isfinite(logits).all():
            raise RecoverableModelError("scene_ascend_output_invalid")
        shifted = logits[0] - np.max(logits[0])
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        predicted = int(np.argmax(probabilities))
        return SceneResult(
            frame_id=item.meta.frame_id,
            trace_id=trace_id,
            scene_label=_SCENE_LABELS[predicted],
            sensor_type=item.meta.sensor_type,
            scene_confidence=float(probabilities[predicted]),
            model_version=self.model_version,
        )


class AscendDecisionEngine:
    def plan(self, scene: SceneResult, quality: QualityResult) -> StrategyResult:
        if scene.sensor_type is SensorType.UNKNOWN:
            return StrategyResult(
                frame_id=scene.frame_id,
                trace_id=scene.trace_id,
                detector_id="baseline",
                preprocess_ops=("raw",),
                input_size=(640, 512),
                conf_threshold=0.25,
                nms_threshold=0.45,
                fusion_mode="none",
                fallback_used=True,
                strategy_version=self.model_version,
                warnings=("unknown_sensor",),
            )
        logits = np.asarray(
            self.runtime.run(build_decision_features_numpy(scene, quality))[0],
            dtype=np.float32,
        )
        if logits.shape != (1, len(DECISION_CLASSES)) or not np.isfinite(logits).all():
            raise RecoverableModelError("decision_ascend_output_invalid")
        return StrategyResult(
            frame_id=scene.frame_id,
            trace_id=scene.trace_id,
            detector_id=DECISION_CLASSES[int(np.argmax(logits[0]))],
            preprocess_ops=("raw",),
            input_size=(640, 512),
            conf_threshold=0.25,
            nms_threshold=0.45,
            fusion_mode="none",
            fallback_used=False,
            strategy_version=self.model_version,
        )
```

Unknown sensor produces the same explicit baseline strategy and `unknown_sensor` warning as `OnnxDecisionEngine`. Inference failure raises `RecoverableModelError` and never returns fabricated logits.

- [ ] **Step 5: Implement the Ascend YOLO adapter**

Use the existing `letterbox_bgr_to_rgb_chw_float32`, extracted decode/NMS functions, and coordinate restoration. Require exactly one output of shape `[1, 8, candidates]`, finite values, four classes, and original-coordinate `DetectionResult`.

- [ ] **Step 6: Implement lazy detector loading**

`LazyDetector` exposes its stable `detector_id` before loading, creates the underlying detector once on first `detect`, verifies the loaded detector ID, and caches either the valid detector or a `BackendUnavailable` failure. Add `close()` that closes the loaded detector when supported.

- [ ] **Step 7: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_adapters.py tests/test_onnx_yolo_backend.py tests/test_formal_pipeline.py -q
git diff --check
git add detection/onnx_backend.py deployment/ascend/scene_adapter.py deployment/ascend/decision_adapter.py deployment/ascend/detector_adapter.py deployment/ascend/lazy_detector.py tests/test_ascend_adapters.py
git commit -m "feat: add typed Ascend OM model adapters"
```

## Task 6: Register Verified OM Artifacts and Assemble the Ascend Pipeline

**Files:**

- Modify: `pipeline/model_registry.py`
- Modify: `configs/model_registry.yaml`
- Create: `pipeline/ascend_formal.py`
- Create: `tests/test_ascend_formal_pipeline.py`

- [ ] **Step 1: Write failing registry and assembly tests**

Create a temporary registry containing `scene_v1_om`, `decision_v1_om`, `det_ir_v1_om`, and `det_sar_v1_om`. Assert backend, source identity, SoC, CANN version, and hashes are verified before factories run:

```python
def test_ascend_builder_verifies_om_and_uses_lazy_detectors(tmp_path):
    registry, root = write_ascend_registry(tmp_path)
    pipeline = build_ascend_pipeline(
        registry_path=registry,
        artifact_root=root,
        scene_factory=SceneDouble,
        decision_factory=DecisionDouble,
        detector_factory=recording_detector_factory,
    )
    result = pipeline.run(ir_item(), trace_id="ascend-trace")
    assert result.timing.backend == "ascend_om_acl"
    assert result.resolved_detector_id == "det_ir"
    assert loaded_detectors == ["det_ir"]


def test_ascend_builder_rejects_wrong_soc_before_loading(tmp_path):
    registry, root = write_ascend_registry(tmp_path, soc_version="Ascend310B1")
    with pytest.raises(ConfigError, match="soc_version"):
        build_ascend_pipeline(registry_path=registry, artifact_root=root, expected_soc="Ascend310B4")
```

- [ ] **Step 2: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_formal_pipeline.py -q
```

Expected: OM provenance fields and builder are absent.

- [ ] **Step 3: Extend registry provenance narrowly**

Add optional `source_model_id`, `source_sha256`, `soc_version`, `cann_version`, and `conversion_report_path` to `ModelArtifact`. Enforce that backend `ascend_om_acl` requires all five fields, a non-null OM `sha256`, and an artifact ending in `.om`; reject these fields for other backends to prevent ambiguous metadata.

- [ ] **Step 4: Implement the separate Ascend builder**

`build_ascend_pipeline()` must:

- verify the four `_om` entries and actual OM hashes;
- verify source ONNX IDs and SHA256 values still match the registered ONNX entries;
- verify all four OM entries share the expected SoC and CANN version;
- instantiate Scene and Decision immediately;
- register `det_ir` and `det_sar` through `LazyDetector`;
- retain the existing baseline detector only as the explicit `UNKNOWN` sensor fallback;
- assemble through existing `build_pipeline` with backend `ascend_om_acl`;
- avoid imports of PyTorch, TorchVision, Ultralytics, or ONNX Runtime.

- [ ] **Step 5: Convert remaining models and add real registry entries**

After Task 3's Decision smoke OM loads and runs, convert Scene, IR Detector, and SAR Detector using their specs and the same verified SoC/Toolkit. For each report, copy the exact emitted `om_sha256`, source SHA256, SoC, CANN version, and report path into the corresponding registry entry. Use these IDs and paths:

```text
scene_v1_om     artifacts/models/deployment/ascend310b4/scene_v1/model.om
decision_v1_om  artifacts/models/deployment/ascend310b4/decision_v1/model.om
det_ir_v1_om    artifacts/models/deployment/ascend310b4/det_ir_v1/model.om
det_sar_v1_om   artifacts/models/deployment/ascend310b4/det_sar_v1/model.om
```

If conversion ran in a separate VM or Linux host, copy each OM and its report back to these exact ignored Windows repository paths before editing the registry, then verify their SHA256 values against the Linux reports. A hash mismatch blocks promotion.

Run `load_model_registry()` and `build_ascend_pipeline()` immediately after editing. Do not invent hashes or commit OM files.

- [ ] **Step 6: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_model_registry.py tests/test_ascend_formal_pipeline.py tests/test_formal_pipeline.py -q
git diff --check
git add pipeline/model_registry.py pipeline/ascend_formal.py configs/model_registry.yaml tests/test_ascend_formal_pipeline.py
git commit -m "feat: assemble verified Ascend formal pipeline"
```

Expected: CPU formal tests still pass; OM entries cannot be loaded with wrong hashes or SoC metadata.

## Task 7: Add a Board-Safe Ascend Pipeline CLI

**Files:**

- Create: `tools/run_ascend_pipeline.py`
- Create: `tests/test_ascend_pipeline_cli.py`
- Modify: `tests/test_tool_entrypoints.py`

- [ ] **Step 1: Write failing CLI tests**

Assert required trusted sensor, JSON output, exit `2` on known errors, distinct backend identity, and no eager import of `acl` for `--help`:

```python
def test_ascend_cli_runs_injected_pipeline_and_writes_json(tmp_path):
    output = tmp_path / "result.json"
    code = main(
        ["--image", str(sample), "--sensor", "IR", "--output-json", str(output)],
        pipeline_builder=lambda **kwargs: PipelineDouble(),
    )
    assert code == 0
    assert json.loads(output.read_text())["timing"]["backend"] == "ascend_om_acl"
```

- [ ] **Step 2: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_pipeline_cli.py tests/test_tool_entrypoints.py -q
```

- [ ] **Step 3: Implement the CLI**

Arguments are `--image`, `--sensor IR|SAR|UNKNOWN`, `--registry`, `--artifact-root`, `--expected-soc`, `--device-id`, and `--output-json`. Reuse `load_formal_image_input` and `dumps_json`, call only `build_ascend_pipeline`, and reject a returned backend other than `ascend_om_acl`.

- [ ] **Step 4: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_pipeline_cli.py tests/test_tool_entrypoints.py -q
git diff --check
git add tools/run_ascend_pipeline.py tests/test_ascend_pipeline_cli.py tests/test_tool_entrypoints.py
git commit -m "feat: add Ascend formal pipeline CLI"
```

## Task 8: Add Raw-Model and End-to-End Parity Gates

**Files:**

- Create: `deployment/ascend/parity.py`
- Create: `tools/check_ascend_parity.py`
- Create: `tests/test_ascend_parity.py`

- [ ] **Step 1: Write failing comparator tests**

Test exact structural match, numeric pass/fail, non-finite rejection, detector matching, route mismatch, and backend mismatch:

```python
def test_tensor_parity_records_error_bounds():
    expected = np.asarray([[1.0, 2.0]], dtype=np.float32)
    actual = expected + np.asarray([[1e-6, -1e-6]], dtype=np.float32)
    result = compare_tensor(expected, actual, atol=1e-5, rtol=1e-3)
    assert result["status"] == "pass"
    assert result["max_abs_error"] > 0.0


def test_pipeline_parity_rejects_cpu_backend(onnx_result, ascend_result):
    ascend_result["timing"]["backend"] = "cpu_onnxruntime"
    report = compare_pipeline_results(onnx_result, ascend_result)
    assert report["status"] == "fail"
    assert "backend" in report["mismatches"]
```

- [ ] **Step 2: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_parity.py -q
```

- [ ] **Step 3: Implement raw reference comparison**

Read the spec's `runtime_check` input/output and tolerances, run `AscendModelSession`, require exact output count/shape and finite values, then record `max_abs_error`, `max_rel_error`, `atol`, `rtol`, OM SHA256, source SHA256, SoC, and CANN version. The initial tolerance is exactly the committed spec tolerance; a failure is evidence, not permission to loosen it.

- [ ] **Step 4: Implement Pipeline comparison**

Compare categorical/routing/model-identity/schema fields exactly. Compare scene confidence, detection scores, and matched boxes with explicit tolerances. Match detections by label and descending confidence, reject count differences, and report every mismatch. Require CPU reference backend `cpu_onnxruntime` and device backend `ascend_om_acl`.

- [ ] **Step 5: Add the parity CLI**

Support two modes:

```bash
python3 -m tools.check_ascend_parity model \
  --spec deployment/specs/decision_v1.yaml \
  --om artifacts/models/deployment/ascend310b4/decision_v1/model.om \
  --report artifacts/deployment/ascend310b4/decision_v1/parity.json

python3 -m tools.check_ascend_parity pipeline \
  --cpu-json artifacts/deployment/ascend310b4/references/ir_cpu.json \
  --ascend-json artifacts/deployment/ascend310b4/results/ir_ascend.json \
  --report artifacts/deployment/ascend310b4/results/ir_parity.json
```

Exit `0` only for report status `pass`, otherwise `1` for a completed comparison failure and `2` for invalid inputs/environment.

- [ ] **Step 6: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_parity.py -q
git diff --check
git add deployment/ascend/parity.py tools/check_ascend_parity.py tests/test_ascend_parity.py
git commit -m "feat: add Ascend model and pipeline parity gates"
```

## Task 9: Build a Minimal, Hashed Board Transfer Package

**Files:**

- Create: `tools/package_ascend_deployment.py`
- Create: `tests/test_ascend_package.py`

- [ ] **Step 1: Write failing package tests**

Assert inclusion allowlist, exclusion of PT/ONNX/raw data, stable sorted manifest, SHA256 verification, and refusal to package missing OM entries:

```python
def test_package_contains_only_board_runtime_files(tmp_path):
    archive, manifest = build_package(repository_root=fixture_repo, output_dir=tmp_path)
    names = archive_names(archive)
    assert "pipeline/ascend_formal.py" in names
    assert "artifacts/models/deployment/ascend310b4/scene_v1/model.om" in names
    assert not any(name.endswith((".pt", ".pth", ".onnx")) for name in names)
    assert verify_manifest(archive, manifest) == ()
```

- [ ] **Step 2: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_package.py -q
```

- [ ] **Step 3: Implement deterministic packaging**

Package only required Python modules, schemas, portable configs, the four OM files, conversion/parity reports, and fixed acceptance images. Normalize archive paths to POSIX, sort entries, reject symlinks/path traversal, and emit `manifest.json` containing path, byte size, and SHA256 for every file. Do not package `.git`, datasets, PT/PTH/ONNX weights, training outputs, ZIP handoffs, credentials, or the user's unrelated files.

- [ ] **Step 4: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_package.py -q
git diff --check
git add tools/package_ascend_deployment.py tests/test_ascend_package.py
git commit -m "feat: package verified Ascend board runtime"
```

## Task 10: Transfer, Run IR/SAR Acceptance, and Measure the Device

**Files:**

- Create: `deployment/ascend/device_benchmark.py`
- Create: `tools/benchmark_ascend_pipeline.py`
- Create: `tests/test_ascend_device_benchmark.py`

- [ ] **Step 1: Write failing benchmark tests**

Use an injected pipeline and telemetry reader. Assert warmups are excluded, percentiles are deterministic, FPS is `1000 / avg_latency_ms` for batch one/sequential execution, backend is Ascend, and pre/post health is retained:

```python
def test_benchmark_excludes_warmup_and_records_health():
    report = benchmark_pipeline(
        pipeline=TimedPipeline([50, 40, 20, 30]),
        item=item,
        warmup=2,
        repeat=2,
        telemetry=TelemetryDouble(health="OK"),
    )
    assert report.result.warmup_runs == 2
    assert report.result.measured_runs == 2
    assert report.result.avg_latency_ms == 25.0
    assert report.pre_health == "OK" and report.post_health == "OK"
```

- [ ] **Step 2: Run tests and verify red**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_device_benchmark.py -q
```

- [ ] **Step 3: Implement benchmark and telemetry**

Require backend `ascend_om_acl`, positive repeat count, finite timings, and health `OK` before starting. Record warmup, per-run total latency, average, p95, FPS, model versions, batch `1`, concurrency `1`, input dimensions, inclusion of preprocessing/postprocessing, NPU health, memory, temperature, and power before and after. Abort and report failure if post-run health is not `OK`.

- [ ] **Step 4: Add board benchmark CLI**

Arguments: `--image`, `--sensor`, `--warmup`, `--repeat`, `--registry`, `--expected-soc`, and `--output`. Print/write JSON using existing serialization rules.

- [ ] **Step 5: Verify and commit**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_ascend_device_benchmark.py -q
git diff --check
git add deployment/ascend/device_benchmark.py tools/benchmark_ascend_pipeline.py tests/test_ascend_device_benchmark.py
git commit -m "feat: benchmark Ascend formal pipeline"
```

- [ ] **Step 6: Change the default root password before any router connection**

On the currently isolated direct link:

```bash
passwd
```

Expected: the password changes successfully. Do not record the new password in Git, reports, shell scripts, or chat logs.

- [ ] **Step 7: Correct the board clock before evidence generation**

Prefer NTP only after a secured router connection. Otherwise set the correct local time through the approved system method and verify:

```bash
date --iso-8601=seconds
timedatectl status
```

Expected: current date/time and timezone are correct before benchmark files are written.

- [ ] **Step 8: Transfer and verify the package**

From Windows:

```powershell
scp artifacts\deployment\ascend310b4\package\ascend310b4-pipeline.tar.gz root@192.168.137.100:/root/
scp artifacts\deployment\ascend310b4\package\manifest.json root@192.168.137.100:/root/
```

On the board, unpack into a new explicit directory, run the package verifier, source the installed CANN environment, and rerun the environment audit. Do not overwrite `/usr/local/Ascend` or the TF boot configuration.

- [ ] **Step 9: Run fixed IR and SAR Pipeline acceptance**

```bash
python3 -m tools.run_ascend_pipeline \
  --image artifacts/acceptance/ir.png \
  --sensor IR \
  --expected-soc "$ASCEND_PIPELINE_SOC_VERSION" \
  --output-json artifacts/deployment/ascend310b4/results/ir_ascend.json

python3 -m tools.run_ascend_pipeline \
  --image artifacts/acceptance/sar.png \
  --sensor SAR \
  --expected-soc "$ASCEND_PIPELINE_SOC_VERSION" \
  --output-json artifacts/deployment/ascend310b4/results/sar_ascend.json
```

Expected: both exit `0`, backend is `ascend_om_acl`, IR resolves `det_ir`, SAR resolves `det_sar`, no fallback is used, and both JSON files validate against `schemas/pipeline_result.schema.json`.

- [ ] **Step 10: Run parity and sustained benchmarks**

Run model parity for all four models, Pipeline parity for IR and SAR, then benchmark each modality with a declared warmup and repeat count. Start with `warmup=10`, `repeat=100`; increase sustained duration only after health and memory remain stable.

Expected: all parity reports pass; pre/post health remains `OK`; no memory growth is observed across repeated runs; benchmark JSON identifies timing boundaries and does not mix NPU-only execution with end-to-end FPS.

## Task 11: Document Evidence and Run Final Regression

**Files:**

- Modify: `deployment/README.md`
- Modify: `README.md`
- Test: existing documentation and full regression tests

- [ ] **Step 1: Update deployment documentation with verified facts only**

Document the exact environment report path, CANN/ATC version, SoC value, conversion commands, OM IDs, board CLI, parity commands, benchmark settings, memory policy, and known limitations. Do not copy secret credentials or claim quantization, concurrency, or FPS modes not measured.

- [ ] **Step 2: Update root status only after acceptance passes**

Change the deployment status from “real Ascend pending” to the precise passed scope: frozen Scene/Decision/IR/SAR OM artifacts, single-frame IR/SAR formal Pipeline, parity results, and measured sequential batch-one performance. Keep incremental candidate OM and quantization marked incomplete unless separately delivered.

- [ ] **Step 3: Run the full host regression**

Run:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
git diff --check
```

Expected: all tests pass and formatting check produces no errors.

- [ ] **Step 4: Re-run board acceptance after the final code package**

Rebuild and transfer the package, rerun environment audit, IR/SAR Pipeline, model parity, Pipeline parity, and benchmark commands. Do not rely on evidence produced by an earlier code revision.

- [ ] **Step 5: Verify evidence-to-commit identity**

Record the Git commit SHA in the board evidence summary and verify that every OM, config, acceptance input, and report hash matches the final manifest.

- [ ] **Step 6: Commit documentation and metric summaries**

```powershell
git add README.md deployment/README.md docs/metrics
git commit -m "docs: record Ascend 310B pipeline acceptance"
```

Stage only the reviewed metric summaries intended for Git. Keep raw OM files, raw logs, packages, private images, and credentials ignored.

## Final Acceptance Checklist

- [ ] Environment inventory proves AArch64, Python compatibility, ACL availability, exact CANN/ATC identity, and NPU health without package mutation.
- [ ] Four OM conversion reports link exact ONNX SHA256 values to exact OM SHA256 values for one verified SoC.
- [ ] Four raw-model parity reports pass using committed reference inputs and declared tolerances.
- [ ] IR and SAR Pipeline results use `ascend_om_acl`, select the correct detector, avoid unintended fallback, and validate against Contracts v1 JSON schema.
- [ ] Only the selected detector is loaded during a one-frame run unless memory evidence explicitly approves both.
- [ ] Pre/post NPU health is `OK`; memory, temperature, power, latency, and FPS evidence is finite and reproducible.
- [ ] CPU PyTorch and CPU ONNX formal paths remain unchanged and the full test suite passes.
- [ ] Documentation claims exactly the measured scope; no dry-run, CPU, or generated command is presented as real 310B execution.
