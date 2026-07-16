# Module README Interface Migration Design

## Goal

Synchronize the documentation for every module directly affected by the reviewed hardening branch, so teammates can understand exactly what changed from `develop`, which interfaces remain compatible, and what they must change in their own implementations.

This work documents existing behavior only. It does not change production APIs, model status, training results, task ownership, or deployment claims.

## Background

The hardening work changed public behavior across `common/`, `data_pipeline/`, `pipeline/`, `detection/`, and `tools/`. The original documentation task updated the root README, the data README, and integration guides, but later review-driven fixes added further requirements that were not propagated into all affected module README files.

The main Protocol method signatures remain unchanged, but several behavioral contracts and two direct construction/configuration interfaces changed:

- `YoloDetector` now requires explicit `model_version`.
- Model registry entries now require `version` and `reproduce_command` and use stricter portable paths.
- Preprocessors must preserve the complete `FrameMeta`, not a subset.
- Pipeline warnings are aggregated from all stage results.
- Dataset label parsing and materialization now fail strictly instead of silently accepting missing or malformed inputs.
- Public tools support module and direct-script invocation and return structured JSON for typed input failures.

## Scope

### Create

- `common/README.md`
- `tools/README.md`

### Update

- `README.md`
- `data_pipeline/README.md`
- `pipeline/README.md`
- `detection/README.md`
- `tests/test_collaboration_docs.py`

### Explicitly out of scope

- Production Python code or schemas.
- `scene_understanding/README.md`, `decision/README.md`, `incremental/README.md`, and `deployment/README.md`, because their implementation status did not change in this branch.
- Changing any status in `docs/issue_backlog.md`.
- Claiming trained scene models, formal IR/SAR detector metrics, incremental-learning results, CPU/Ascend backends, or device performance.
- Turning the draft model registry example into a claim that real model artifacts exist.

## Documentation Structure

Each affected module README will use a compact migration section with four consistent questions:

1. **Previous version** — what callers could previously assume.
2. **Current version** — the hardened behavior now enforced.
3. **Compatibility** — whether signatures changed or only validation/error behavior changed.
4. **Required action** — what the module owner or caller must update.

The wording will distinguish three compatibility levels:

- **Signature-compatible:** method names and result fields are unchanged, but callers must satisfy stricter validation.
- **Call-site change required:** existing code will fail until a new required argument or registry field is supplied.
- **Workflow change required:** commands and data exchange formats remain recognizable, but generation, publication, or error-handling assumptions must change.

## File Designs

### `common/README.md`

Document `common/` as the stable cross-module foundation and provide the authoritative migration summary for Contracts v1.

Required content:

- The Protocol signatures in `common/interfaces.py` remain unchanged.
- Public numeric fields reject booleans, non-numeric values, non-finite numbers, and invalid ranges.
- Supported NumPy scalar values are normalized to standard Python numbers during serialization.
- Public contracts must not contain image arrays or arbitrary `ndarray` values.
- A preprocessor may change `ImageInput.image` but must preserve the entire `FrameMeta` exactly.
- Warning collections are tuples of unique non-empty snake_case codes.
- Contract/result serialization must use the shared safe serialization functions.
- A short migration checklist for scene, decision, detection, incremental, and deployment owners.

### `tools/README.md`

Document public command entry points and data publication workflows.

Required content:

- The eight public tools and their two supported invocation styles.
- Typed data/configuration failures produce one JSON object on stdout, exit code `2`, and no traceback on stderr.
- Programmer errors are not intentionally swallowed.
- Raw materialization uses copy-and-verify, exact file sets, source snapshots, success-metadata verification, and failure invalidation.
- Bootstrap publishes scene and incremental manifests as one transaction.
- Processed generation uses staging, complete validation, atomic promotion, rollback, and output-path isolation.
- Output directories must not overlap inputs or contain undeclared files.
- A command-oriented migration checklist for downstream users.

### `data_pipeline/README.md`

Retain the existing status and strict data behavior, then add a consumer-focused migration section.

Required content:

- Empty label files remain valid zero-target samples.
- Missing, malformed, non-UTF-8, non-finite, out-of-range, or case-mismatched labels fail.
- `MultiModalManifestDataset` classification mode raises an input error for unknown scene labels instead of returning target `-1`.
- Detection mode uses the shared strict YOLO parser.
- Portable downstream manifests use paths relative to the manifest file.
- `artifacts/data_manifest.csv` remains a local absolute-path audit artifact and is not shared.
- Callers must not rely on stale extra files, hardlinks, or partial success metadata.

### `pipeline/README.md`

Document pipeline-facing behavioral changes while preserving the `reference_v1` status.

Required content:

- Protocol method signatures are unchanged.
- Preprocessing must preserve complete `FrameMeta` identity.
- Pipeline result identity checks remain strict for `frame_id` and `trace_id`.
- Final warnings aggregate scene, quality, strategy, detection, incremental, timing, and fallback warnings in stable first-seen order.
- Registry loading validates traceability fields and portable paths but does not load model weights.
- Reference components still do not represent formal model accuracy or Ascend performance.
- Module owners must update warnings and metadata handling without changing private tensor formats across the Pipeline boundary.

### `detection/README.md`

Document the only direct constructor-breaking change and its resource-registration dependency.

Required content:

- `Detector.detect(ImageInput, DetectionRequest)` and `DetectionResult` fields remain unchanged.
- `YoloDetector(...)` now requires keyword-only `model_version`.
- `model_version` must normally come from a validated registry entry, not a weight filename.
- Registry entries require `version` and `reproduce_command`; formal resources require SHA256 and real paths.
- Detection training/data consumers must treat missing or malformed labels as errors and empty labels as valid zero-target samples.
- Existing formal-model gaps and `partial` status remain unchanged.

### Root `README.md`

Add a short migration index rather than duplicating all module-specific details.

Required content:

- State that Protocol signatures remain stable while validation and resource/data workflows became stricter.
- Link to `common/README.md`, `data_pipeline/README.md`, `pipeline/README.md`, `detection/README.md`, and `tools/README.md`.
- Highlight the two required caller changes: explicit `YoloDetector.model_version` and registry `version`/`reproduce_command`.
- Preserve existing module-status and reference-boundary statements.

## Testing Design

Extend `tests/test_collaboration_docs.py` before editing the README files.

The tests will require:

- Both new README files exist.
- Every affected README contains a migration section or equivalent structured wording.
- `common/README.md` records unchanged Protocol signatures, complete `FrameMeta`, strict numeric values, warnings, and safe serialization.
- `tools/README.md` lists all eight tools, both invocation styles, JSON error behavior, raw/processed transaction behavior, and rollback semantics.
- `pipeline/README.md` records complete metadata preservation and stable warning aggregation.
- `detection/README.md` shows an explicit `model_version` constructor example and registry-derived version.
- `data_pipeline/README.md` records strict label and unknown-scene behavior.
- Root README links to the affected module documents.
- No affected README claims that formal scene/detection/incremental models or Ascend results were produced by this hardening work.

Tests should validate important semantic combinations, not only isolated keywords. They may extract and compile small Python examples where that materially proves the documented interface.

## Verification

The implementation is complete only when all of the following pass:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py
& .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
git diff --check
```

The final handoff will list the README files created or updated, summarize caller-required changes, report the exact test count, and make no claims about formal model or hardware completion.

## Compatibility Summary

| Area | Compatibility | Required teammate action |
| --- | --- | --- |
| Core Protocol methods | Signature-compatible | Keep implementations; recheck validation and warnings |
| Contracts numeric values | Stricter behavior | Emit finite real numeric values; do not use booleans as numbers |
| Preprocessor metadata | Stricter behavior | Preserve the complete existing `FrameMeta` object |
| Pipeline warnings | Additive behavior | Return valid warning tuples and expect final aggregation |
| YOLO detector construction | Call-site change required | Pass explicit `model_version` |
| Model registry | Configuration change required | Add `version` and `reproduce_command`; use portable paths |
| Dataset labels | Stricter behavior | Treat missing/malformed labels as errors; preserve empty labels |
| Raw/processed generation | Workflow change required | Use isolated output paths and trust success only after completed publication |
| Public CLI errors | Workflow change required | Parse stdout JSON and exit code `2` for typed failures |

