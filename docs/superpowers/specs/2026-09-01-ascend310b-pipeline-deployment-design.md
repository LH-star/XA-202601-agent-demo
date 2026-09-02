# Ascend 310B4 Formal Pipeline Deployment Design

**Date:** 2026-09-01
**Status:** Approved design; implementation not started

## Objective

Deploy the repository's existing formal IR/SAR Pipeline on the CP-Std-AI development board's Ascend 310B4 NPU. The board-side application must preserve Contracts v1, routing semantics, preprocessing, postprocessing, warnings, timing, and final JSON behavior while replacing CPU ONNX Runtime inference with CANN/AscendCL execution of OM models.

Success means that both an IR sample and a SAR sample complete the full formal Pipeline on the board, use OM/ACL for every promoted model stage, produce schema-valid `PipelineResult` JSON consistent with the frozen CPU ONNX reference, and generate auditable device timing and memory evidence. Merely copying the repository to the board, running CPU ONNX Runtime, generating ATC commands, or producing OM files does not satisfy the objective.

## Current Baseline

The repository already provides:

- Contracts v1 and the formal Pipeline controller;
- a CPU PyTorch formal assembly;
- a full CPU ONNX Runtime formal assembly;
- registered and SHA256-pinned Scene, Decision, IR Detector, and SAR Detector ONNX artifacts;
- model-specific reference inputs and reference outputs;
- common preprocessing, YOLO host NMS, and original-coordinate restoration;
- deployment specifications and an audited ATC command builder.

The repository does not yet provide:

- an AscendCL model session;
- OM-backed Scene, Decision, or Detector adapters;
- an Ascend-specific formal Pipeline assembly;
- executed ATC conversion reports for the target board;
- CPU/OM parity evidence;
- real 310B timing, memory, FPS, or stability results.

The board has passed receipt-level checks: Ubuntu boots, SSH works, `npu-smi` identifies one 310B4 device, and NPU health is `OK`. This proves device availability but not model or Pipeline compatibility.

## Constraints

1. Do not upgrade the board driver, firmware, or CANN packages until the installed version set and vendor compatibility requirements have been recorded.
2. Do not assume that `npu-smi 23.0.rc3` is the CANN Toolkit version.
3. Do not assume that the repository's example `Ascend310B1` SoC value is correct for this 310B4 device. The actual ATC-supported value must be discovered from the selected Toolkit.
4. Treat Windows as the development and transfer host. Run ATC only in a supported Linux Toolkit environment unless the board is proven to contain a compatible ATC installation.
5. Do not require PyTorch, Ultralytics, or ONNX Runtime in the board's Ascend execution path.
6. Do not silently fall back from OM/ACL to a CPU backend. A fallback, if explicitly requested for diagnosis, must be visible in backend identity and warnings.
7. Preserve the existing user artifacts and uncommitted repository files. Model artifacts remain outside Git under `artifacts/`.
8. Keep IR and SAR as independently routed modalities. No multimodal fusion is introduced by this work.

## Considered Approaches

### Selected: native OM/AscendCL adapters behind existing Protocols

Convert the four frozen ONNX models to OM, implement a small reusable AscendCL session, adapt each model's raw OM output to the existing module Protocol, and assemble those adapters through a new Ascend formal builder.

This approach preserves the repository architecture, proves real NPU execution, keeps hardware-specific buffers inside deployment adapters, and allows CPU/OM parity tests at module and Pipeline levels.

### Rejected as final path: CPU ONNX Pipeline on the board

This can test AArch64 packaging and generic Pipeline dependencies, but it does not exercise the 310B NPU and cannot produce valid Ascend performance evidence. It may be used only as a diagnostic comparison if the board supports the dependency set.

### Rejected: migrate the repository to Ascend PyTorch

This would widen the dependency surface, disturb existing adapters, and couple the application to a different training/runtime stack without solving the already-defined ONNX-to-OM handoff. It is unnecessary for the deployment objective.

## Architecture

The existing controller and Contracts v1 remain unchanged. Hardware-specific code is introduced below the module interfaces:

```text
Image file + trusted sensor metadata
    -> existing image loader and preprocessing
    -> AscendSceneAnalyzer
         -> AscendModelSession(scene_v1.om)
    -> existing BasicQualityEstimator
    -> AscendDecisionEngine
         -> AscendModelSession(decision_v1.om)
    -> existing DetectorRouter
    -> AscendYoloDetector for the selected modality
         -> existing letterbox/RGB/NCHW preprocessing
         -> AscendModelSession(det_ir_v1.om or det_sar_v1.om)
         -> existing YOLO decode, host NMS, and coordinate restoration
    -> existing IncrementalBuffer proxy
    -> existing V1Pipeline timing/warnings/serialization
    -> schema-valid PipelineResult JSON
```

The planned implementation units are:

### Environment inventory

A read-only board inventory records CPU architecture, OS, Python version, disk space, current time, driver/firmware/CANN packages, CANN environment paths, `atc` availability, `acl` Python import availability, NPU health, and supported SoC values. The resulting JSON or text report becomes deployment evidence and determines the conversion environment. It must not install or upgrade software.

### ATC conversion workflow

The existing `deployment.ascend.convert_atc` preflight remains the source of artifact, registry, input-shape, and SHA256 validation. Implementation extends the evidence around actual execution without bypassing those gates.

Conversion is staged:

1. Convert and load one small model first to prove Toolkit, operator package, SoC, OM format, and ACL runtime compatibility.
2. Convert Scene and Decision models and verify their reference tensors.
3. Convert one detector and verify raw output plus postprocessing.
4. Convert the second detector only after the first detector path passes.

Each OM receives a conversion report containing source SHA256, deployment spec, Toolkit/ATC version, exact SoC value, exact command, return code, stdout/stderr, OM SHA256, and timestamp. Failed conversion never creates a promoted registry entry.

### AscendModelSession

`AscendModelSession` owns only generic device-runtime responsibilities:

- initialize and finalize ACL ownership safely;
- select device and create/destroy context and stream;
- load/unload an OM model;
- discover model input/output descriptors;
- allocate and release host/device buffers;
- validate input count, shape, dtype, and byte size;
- copy input to device, execute, synchronize, and copy outputs to host;
- return NumPy arrays without leaking ACL buffers into Contracts v1;
- expose measured load, host-to-device, execute, device-to-host, and total latency;
- release partially created resources after any failure.

Session lifecycle must be deterministic and idempotent. Error messages include the ACL operation and return code but never convert failures into empty successful predictions.

### Model adapters

Each adapter owns model-specific input and output semantics:

- `AscendSceneAnalyzer` implements `SceneAnalyzer` and converts the Scene OM result into `SceneResult`.
- `AscendDecisionEngine` implements `DecisionEngine` and converts Decision OM features and logits into `StrategyResult`.
- `AscendYoloDetector` implements `Detector`, reuses the registered 640x640 preprocessing contract, interprets the OM raw output, applies host NMS exactly once, and restores boxes to original image coordinates.

Model identities remain logical identities such as `scene_v1@1.0.0` and `det_ir_v1@1.0.0`; the runtime backend is recorded separately as an Ascend OM/ACL backend. Private arrays and ACL handles remain inside adapters.

### Ascend formal assembly

A new `build_ascend_pipeline` assembly is separate from `build_formal_pipeline`. It verifies OM registry entries and OM SHA256 values, constructs only Ascend adapters, and uses the existing `build_pipeline` function.

The assembly must not import ONNX Runtime, PyTorch, or Ultralytics as part of normal board startup. It exposes the same trusted `--sensor IR|SAR` requirement as the current formal CLI and reports a distinct backend identity such as `ascend_om_acl`.

Detector memory policy is measured rather than assumed. The first implementation may construct both detector adapters only if memory evidence shows safe headroom. Otherwise, the builder constructs or loads only the detector required by the trusted sensor type, or introduces a bounded lazy-load model manager. No optimization is accepted without before/after NPU memory evidence.

## Data and Artifact Flow

The Windows repository remains the source of truth for code, registry metadata, frozen ONNX files, reference tensors, and CPU reference results. A supported Linux Toolkit environment consumes verified ONNX handoffs and produces OM files plus conversion reports. The board receives a minimal package containing application code, required Python dependencies, OM files, model metadata, fixed IR/SAR acceptance samples, and frozen expected results.

File transfer uses SSH/SCP over the isolated direct Ethernet link. The board does not need Internet access for the initial deployment. If Internet access is later enabled, the default root password must be changed first.

Generated OM files, reports, logs, and benchmark results live under ignored `artifacts/` paths. Git stores only code, portable configuration, tests, documentation, and final summarized metrics.

## Error Handling and Observability

The deployment fails closed for:

- missing or mismatched model artifacts;
- unsupported SoC or ATC operator errors;
- incompatible OM/runtime versions;
- ACL initialization, allocation, copy, execution, or synchronization failures;
- unexpected tensor count, shape, dtype, or size;
- non-finite model outputs;
- postprocessing contract violations;
- unavailable requested detector;
- JSON schema violations.

Runtime reports distinguish initialization, model loading, preprocessing, H2D, NPU execution, D2H, postprocessing, and total Pipeline time. Device health, temperature, power, and memory are sampled before and after benchmark runs. The board clock is corrected before formal evidence is generated so timestamps are meaningful.

## Verification Strategy

### Host regression

- Existing full test suite remains green.
- Existing CPU PyTorch and CPU ONNX formal Pipeline behavior remains unchanged.
- New Ascend code has unit tests using a fake ACL boundary for lifecycle, tensor validation, cleanup, error propagation, backend identity, and timing semantics.
- ATC command tests use the discovered SoC value in real reports while retaining injection-friendly examples in unit tests.

### Per-model parity

For every model, run the same registered reference input through CPU ONNX Runtime and OM/ACL. Compare raw output count, shape, dtype, finite values, and numeric values using model-specific tolerances established from evidence. Tolerances must be recorded rather than chosen after observing a desired result.

For detectors, separately compare raw model output and final host postprocessing. Required final comparisons include class ID, confidence, empty-detection behavior, NMS behavior, and original-image `xyxy_pixels` coordinates.

### Pipeline parity

At least one fixed IR image and one fixed SAR image are run through both CPU ONNX and Ascend formal Pipelines. The comparison verifies:

- selected/requested/resolved detector identity;
- scene, quality, decision, and detection result structure;
- warning and fallback semantics;
- model identities;
- final JSON schema;
- absence of unintended CPU inference fallback.

Expected floating-point differences are evaluated with documented tolerances; categorical and routing fields must match exactly.

### Device acceptance

The acceptance run records:

- `npu-smi` health before and after;
- per-model and end-to-end warmup-excluded latency;
- NPU execution time and full application time as separate values;
- throughput/FPS with batch and concurrency explicitly stated;
- NPU memory before loading, after each model load, and at peak;
- temperature and power at idle and under load;
- a sustained run with zero crashes, resource leaks, non-finite outputs, or health degradation.

No FPS claim is accepted unless it identifies input size, model set, preprocessing/postprocessing inclusion, warmup count, measured iteration count, batch size, concurrency, and timing boundary.

## Acceptance Criteria

Implementation is complete only when all of the following are true:

1. Board environment and conversion environment are recorded without unapproved driver or firmware changes.
2. All promoted OM files were converted from the registered ONNX SHA256 values for the verified target SoC and have their own SHA256 values.
3. OM/ACL per-model reference checks pass for Scene, Decision, IR Detector, and SAR Detector.
4. The Ascend Pipeline runs fixed IR and SAR samples and produces schema-valid `PipelineResult` JSON.
5. Routing and categorical outputs match the frozen CPU ONNX baseline exactly; floating outputs satisfy documented tolerances.
6. Backend evidence proves promoted model stages used OM/ACL and did not silently run on CPU.
7. Detector postprocessing applies NMS once and restores coordinates to the original image space.
8. Device memory remains within safe measured headroom for the selected loading policy.
9. NPU health remains `OK` before and after the sustained acceptance run.
10. Benchmark and environment reports are reproducible and contain no fabricated or dry-run hardware claims.

## Out of Scope

- training or fine-tuning models on the board;
- changing model accuracy, dataset splits, or routing policy;
- quantization before the FP32/FP16 baseline Pipeline is correct;
- multimodal fusion;
- driver or firmware upgrades without a separately reviewed compatibility need;
- production service orchestration, remote fleet management, or automatic OTA updates;
- replacing Contracts v1 or rewriting the existing Pipeline controller.

## Implementation Sequence

1. Add read-only environment inventory and capture the actual board/toolkit report.
2. Freeze CPU reference samples and Pipeline outputs from the current verified artifacts.
3. Establish the supported Linux ATC environment and prove one-model conversion and load.
4. Implement and unit-test `AscendModelSession` using a fake ACL boundary.
5. Convert and parity-test Scene and Decision models.
6. Convert and parity-test the IR detector, including host postprocessing.
7. Convert and parity-test the SAR detector.
8. Add the Ascend model registry entries and `build_ascend_pipeline` assembly.
9. Add a board CLI/package path and run IR/SAR Pipeline parity tests.
10. Measure memory, latency, FPS, temperature, power, and sustained stability; publish auditable results.
