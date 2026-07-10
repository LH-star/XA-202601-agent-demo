# XA-202601 Data Engineering Hardening Design

## Goal

Raise the existing data-engineering MVP to a reproducible competition handoff without expanding into model training, incremental-learning algorithms, or device deployment.

## Scope

This change covers seven connected gaps:

1. Protect original data by copying files into derived YOLO datasets by default instead of creating hard links.
2. Make documented `python tools/<script>.py` commands work from the repository root in a clean environment.
3. Make CLAHE deterministic and auditable: use OpenCV CLAHE when available and fail clearly when it is not installed; never silently substitute histogram equalization.
4. Reject non-empty processed output directories unless the caller explicitly requests replacement, preventing stale images and labels from surviving a rerun.
5. Record image mode/channel information in the audit report and manifest while preserving the existing required manifest fields.
6. Put image processing in a shared `data_pipeline` module used by both offline dataset generation and online pipeline preprocessing.
7. Synchronize requirements, artifacts, README, handoff documents, and experiment conclusions with verified results.

## Non-Goals

- Training or replacing the scene-recognition model.
- Implementing incremental-learning algorithms, New-mAP/KRR, model promotion, ONNX/OM conversion, or ACL deployment.
- Assuming IR/SAR spatial registration or adding synchronized multimodal augmentation.
- Changing the confirmed scene labels, sensor types, object classes, or existing train/val/test membership.
- Modifying any file in the original dataset directory.

## Architecture

Create `data_pipeline/image_processing.py` as the single implementation point for `raw`, `clahe`, `denoise`, `denoise_light`, `denoise_medium`, `denoise_strong`, `sharpen`, `brightness`, and `clahe_denoise`. It exposes parameter lookup, sensor-aware mode selection, PIL image processing, and an `ImagePreprocessor` adapter for the runtime pipeline.

`tools/make_processed_yolo_dataset.py` remains the CLI and dataset materializer, but delegates all pixel operations to the shared module. `pipeline/controller.py` receives an optional preprocessor and applies the strategy's mode before detection. The default demo preprocessor maps legacy planner names (`contrast`, `normalize`, `safe_resize`) to conservative operations so existing behavior remains runnable.

## Data Safety And Output Rules

`tools/prepare_yolo_dataset.py` copies source images and labels by default. Existing files are accepted only when their SHA256 matches the source; mismatches fail instead of being silently skipped. This protects the source directory from downstream writes through NTFS hard links.

Processed dataset creation requires a missing or empty output directory. An explicit `--overwrite` option may replace an existing generated dataset only after verifying that the destination is inside the repository `artifacts` directory. The implementation must not delete arbitrary user paths.

After generation, every split is validated for exact image-label stem equality. Labels are copied byte-for-byte and checked against source label hashes.

## Audit Changes

The audit records each image's PIL mode and channel count and reports aggregate mode counts. Unknown sensor or scene values are fatal because only `IR`, `SAR`, `air`, `sea`, `urban`, and `forest` are confirmed. Existing CSV columns remain in their current order, with `image_mode` and `num_channels` appended for compatibility.

The report also includes sensor-by-scene coverage so the missing SAR-air combination is visible to the scene-recognition team.

## CLAHE And Presets

OpenCV is the required CLAHE backend. If `cv2` is unavailable and a CLAHE mode is requested, processing raises an actionable error and produces no completed dataset report. The training requirements file declares OpenCV and Ultralytics/PyTorch dependencies.

IR and SAR preset dictionaries become the parameter source for sensor-specific operations. The augmentation report records the selected sensor mode, effective parameters, implementation backend, image counts, and label hash validation result.

`denoise` remains an alias of `denoise_light` for backward compatibility. Documentation explicitly states that these two datasets are pixel-identical and must not be treated as independent experiments.

## CLI And Packaging

All tool scripts support both forms from the repository root:

```powershell
python tools/prepare_yolo_dataset.py --help
python -m tools.prepare_yolo_dataset --help
```

`requirements.txt` stays lightweight for auditing and manifest generation. A new `requirements-train.txt` includes training and CLAHE dependencies. README commands specify which environment is required.

## Testing

Regression tests cover:

- source and materialized files are not hard-linked;
- a mismatched existing destination fails;
- non-empty processed output fails without explicit replacement;
- CLAHE fails clearly without OpenCV;
- offline and runtime preprocessing use the same implementation;
- pipeline actually passes the processed image to the detector;
- audit records RGB/RGBA/L modes and rejects unknown metadata;
- all script entry points support direct execution;
- processed labels remain byte-identical and stems remain aligned.

The final verification reruns the full pytest suite, a read-only audit of all 750 source samples, manifest row counts, split leakage checks, image-label alignment, label hashes, and CLI smoke tests.

## Documentation And Experiment State

README and data-engineering reports will record the verified 10-epoch results for denoise light/medium/strong and SAR-only denoise. SAR-only denoise is the current leading candidate; medium and strong denoise degrade performance; `denoise_light` and legacy `denoise` are identical. The incomplete duplicate `baseline_sar_denoise_10epoch-2` run is not used as a final result.

## Acceptance Criteria

- Original dataset hashes are unchanged.
- Fresh `python tools/...` commands run after installing the documented requirements.
- Every generated candidate contains `dataset.yaml`, both split manifests, and `augmentation_report.md`.
- All manifests contain 750 rows and all split image-label stems match.
- All processed labels are byte-identical to raw labels.
- Runtime preprocessing is executed and shares code with offline preprocessing.
- Full pytest suite passes.
