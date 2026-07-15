# XA-202601 Reviewed Hardening Fixes Design

## Goal

Fix every reproducible issue identified by the 2026-07-15 repository review while preserving the existing Contracts v1 public surface wherever safety does not require stricter behavior.

The result must protect restricted source data, reject ambiguous labels and metadata, keep Python contracts aligned with JSON Schema, preserve full frame identity through preprocessing, aggregate warnings consistently, make model versions traceable, and keep documented CLI entry points executable.

## Scope

This change covers:

1. safe raw dataset materialization;
2. transactional processed-dataset generation;
3. strict shared YOLO label parsing;
4. strict and reproducible image processing, including CLAHE;
5. Contracts v1 numeric validation;
6. full `FrameMeta` identity preservation and warning aggregation;
7. model registry and YOLO model-version traceability;
8. unknown sensor/scene audit failures;
9. direct and module-style CLI compatibility;
10. replacement of obsolete pipeline pseudocode with a real V1 example;
11. regression tests for every reviewed failure.

## Non-Goals

- Train or evaluate new scene, detection, incremental, or deployment models.
- Change the frozen `base_split_v1` assignment or canonical hashes.
- Modify restricted source data or existing `artifacts/` during development or verification.
- Add an automatic force-delete option for non-empty output directories.
- Implement the unrelated research tasks in the older data-engineering hardening plan.

## Design Principles

- **Source data is immutable.** Generated training data must never share mutable file content with restricted source files.
- **Failure is explicit.** Missing labels, malformed values, unknown metadata, dependency gaps, and path conflicts fail with actionable context.
- **Generation is transactional.** A failed candidate build must not replace a valid output or leave a partial output presented as complete.
- **One rule, one implementation.** Dataset loading, auditing, and manifest generation share label semantics; offline image processing shares one implementation and parameter source.
- **Contracts and schemas agree.** A Python contract instance that passes validation must serialize to the declared JSON type.
- **Compatibility is preserved unless unsafe.** Public names and Protocol signatures remain stable; unsafe leniency is intentionally removed.

## 1. Safe Raw Dataset Materialization

Replace `_link_or_copy()` with copy-or-verify behavior:

- new destinations are created with `shutil.copy2()`;
- hard links are never created;
- an existing destination is accepted only when its SHA256 matches the source;
- a mismatched existing destination fails before manifests claim success;
- manifest hashes continue to describe the frozen source identity;
- materialized image and label targets are verified before returning success.

The bootstrap coordinator retains its existing full-set validation as a second defense. Direct use of `materialize_dataset()` receives the same mismatch protection instead of relying on bootstrap-only checks.

## 2. Transactional Processed-Dataset Generation

`make_processed_dataset()` performs preflight validation before writing:

- resolve source and destination paths;
- reject equal paths;
- reject either path containing the other;
- reject an existing non-empty destination;
- require the source YOLO tree and label tree to exist;
- validate the planned source image/label stem sets.

Generation occurs in a unique temporary directory adjacent to the requested destination. The tool processes images, copies labels byte-for-byte, writes portable relative-path manifests, and validates:

- exact image/label stem equality per split;
- copied-label SHA256 equality with the source;
- expected image counts;
- every manifest path resolves inside the generated dataset;
- every manifest row points to an existing image and label.

Only after all checks pass is the staging directory promoted to the destination. On failure, only the tool-owned staging directory is removed. The tool never recursively deletes an arbitrary caller-provided destination.

For `raw` mode, images are copied byte-for-byte instead of being decoded and re-encoded. Processed modes retain source identity hashes and record processing parameters and backend in the augmentation report.

## 3. Shared Strict YOLO Label Parsing

Add a focused parser in `data_pipeline/` and use it from Dataset loading, auditing, and incremental-manifest generation.

Rules:

- a present, empty label file is a valid zero-object sample;
- a missing label file is an error;
- every non-empty row has exactly five fields;
- class ID is a non-negative integer and, when a class count is supplied, is in range;
- coordinates are finite numbers;
- center coordinates, width, height, and box edges satisfy the existing YOLO bounds policy;
- errors identify the label path and line number.

The audit layer converts parser failures into `AuditIssue` records. Dataset loading raises `InputError`. Incremental-manifest generation refuses to emit a row when its label is missing or invalid; it no longer discards issues.

## 4. Reproducible Image Processing

Move pixel operations and sensor-aware preset selection to `data_pipeline.image_processing`.

- `augmentation_ir.py` and `augmentation_sar.py` remain the parameter sources.
- The offline dataset tool delegates processing to the shared module.
- CLAHE requires OpenCV. Missing OpenCV or an OpenCV processing failure raises an actionable configuration/backend error.
- `ImageOps.equalize` is not an implicit CLAHE substitute.
- The augmentation report records the effective mode, parameters, implementation backend, and per-sensor counts.
- Existing denoise aliases remain supported.

The online V1 reference pipeline continues to use the injected `Preprocessor` Protocol. This change does not make a candidate enhancement the default online behavior.

## 5. Contract and Pipeline Invariants

### Numeric values

`_finite()` accepts real numeric values, including supported NumPy real scalars, and excludes booleans. Strings and arbitrary float-coercible objects are rejected with `ContractError`. Range and finite checks remain unchanged.

### Frame identity

`V1Pipeline._assert_preprocess_identity()` compares the complete `FrameMeta` value. A preprocessor may change only the image array; it may not change `frame_id`, paths, sensor, scene, split, dimensions, hash, process version, or contract version.

### Warning aggregation

`PipelineResult.warnings` contains ordered, unique warning codes from:

1. scene;
2. quality;
3. strategy;
4. detections;
5. incremental selection;
6. timing;
7. Pipeline router/detector fallback.

Nested results retain their own warnings. The top-level list is the stable summary for monitoring and logging.

## 6. Model Traceability

Extend `ModelArtifact` and registry parsing with required non-empty `version` and `reproduce_command` fields. Update the example registry and documentation together. Unknown registry fields are rejected so misspelled traceability fields cannot disappear silently.

`sha256` remains optional for draft metadata whose artifact is not finalized, but documentation continues to require it before formal integration.

`YoloDetector` requires an explicit non-empty `model_version` constructor argument. `DetectionResult.model_version` uses that value and never infers version identity from a generic filename such as `model.pt` or `best.pt`.

## 7. Audit, CLI, and Documentation

- `audit_dataset()` emits fatal issues for unknown sensor or scene metadata.
- Classification Dataset loading rejects scene labels absent from `scene_to_index`; it does not return `-1` silently.
- Data-related CLIs catch typed project errors and produce clear non-zero failures.
- Public scripts support both `python -m tools.<name>` and `python tools/<name>.py --help` from the repository root.
- `docs/call_examples.md` replaces private `predict()`/dictionary pseudocode with an executable `load_v1_image_input()` plus `build_v1_demo_pipeline()`/`V1Pipeline.run()` example and preserves the reference-model disclaimer.

## 8. Error Semantics

- Contract type and invariant violations raise `ContractError`.
- Model registry and missing processing backend errors raise `ConfigError`.
- Missing or malformed images, labels, and manifest metadata raise `InputError` at runtime-facing boundaries.
- Library functions preserve the originating file and line context in exception messages.
- CLI entry points catch `AgentError`, `OSError`, and argument/value errors at their outer boundary and return exit code 2 with a structured or concise message.

No silent algorithm substitution, skipped invalid label, implicit negative target, or stale destination acceptance remains.

## 9. Test-Driven Implementation

Each change begins with a failing regression test. Tests use `tmp_path` and never write to restricted source data or existing repository artifacts.

Required coverage:

- input equals output, overlapping paths, and non-empty processed output;
- generated files are independent copies, not hard links;
- existing matching targets are accepted and mismatches fail;
- a failed processed build does not publish the destination;
- source hashes stay unchanged;
- processed image/label stems match and labels are byte-identical;
- missing, malformed, non-finite, out-of-range, and invalid-class labels fail;
- a real empty label file remains valid;
- unknown sensor/scene metadata is fatal;
- unknown classification targets fail;
- CLAHE without OpenCV fails explicitly;
- numeric strings and arbitrary coercible objects fail Contracts v1;
- every `FrameMeta` field is protected;
- top-level warnings are ordered and deduplicated;
- model registry traceability fields are required and unknown fields fail;
- YOLO model versions are explicit and distinguish models with identical filenames;
- direct and module-style CLI `--help` entry points succeed;
- the documented V1 example uses real public APIs.

Final verification runs:

1. focused tests after each red/green cycle;
2. the complete pytest suite;
3. JSON Schema tests;
4. CLI help smoke tests;
5. a read-only audit of the 750-sample source dataset;
6. `git diff --check` and a clean review of changed files.

## 10. Compatibility and Migration

Stable imports from `common.contracts` and all Protocol method signatures remain unchanged.

Intentional stricter behavior:

- numeric strings no longer count as numbers;
- missing labels no longer count as empty samples;
- unknown scene targets no longer become `-1`;
- unknown sensor/scene metadata no longer passes audit;
- non-empty or overlapping processed outputs are rejected;
- mismatched existing materialized files are rejected;
- CLAHE no longer silently changes algorithm;
- YOLO callers must pass `model_version`;
- registry entries must provide version and reproduction metadata.

Callers receive explicit errors describing the required correction. Documentation and examples change in the same implementation so no supported workflow relies on the removed behavior.

## Acceptance Criteria

The work is accepted when:

- all reviewed failure reproductions have regression tests and pass;
- no generated dataset path can mutate restricted source files;
- failed candidate generation cannot be mistaken for a complete dataset;
- Python contracts serialize to values accepted by their schemas;
- Pipeline identity and warning behavior match the documented contract;
- label and metadata corruption cannot enter training silently;
- model results identify an explicit version;
- both supported CLI invocation styles work;
- all existing and new tests pass;
- the real 750-sample audit remains 750 images, 750 labels, 2957 boxes, four classes, zero fatal issues, and zero duplicate groups;
- the Git diff contains no original data, generated artifacts, or unrelated changes.
