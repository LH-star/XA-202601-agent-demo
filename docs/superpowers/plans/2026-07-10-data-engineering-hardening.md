# XA-202601 Data Engineering Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Harden the existing data-engineering MVP so its documented commands, generated datasets, preprocessing behavior, audit metadata, and handoff documentation are reproducible and safe for competition use.

**Architecture:** Pixel operations move into a shared `data_pipeline.image_processing` module consumed by the offline generator and runtime pipeline. Dataset materialization becomes copy-based and hash-validated, while audit and CLI behavior gain explicit validation instead of silent fallbacks.

**Tech Stack:** Python 3.10+, Pillow, NumPy, PyYAML, optional OpenCV for CLAHE, pytest, Ultralytics/PyTorch for training only.

---

### Task 1: Safe YOLO materialization and direct CLI execution

**Files:**
- Modify: `tests/test_dataset_split.py`
- Modify: `tools/prepare_yolo_dataset.py`
- Modify: `tools/build_scene_manifest.py`
- Modify: `tools/build_incremental_manifest.py`
- Modify: `tools/run_demo.py`

- [ ] Add tests asserting materialized files are copies, existing mismatched destinations fail, and tool scripts run with `--help` without repository-root `PYTHONPATH`.
- [ ] Run the focused tests and confirm failures expose hard-link use, silent existing-file acceptance, and package import errors.
- [ ] Replace `_link_or_copy` with copy-or-verify behavior and add the minimal direct-script import bootstrap.
- [ ] Rerun focused tests and confirm they pass.

### Task 2: Shared image-processing implementation and strict CLAHE

**Files:**
- Create: `data_pipeline/image_processing.py`
- Modify: `data_pipeline/augmentation_ir.py`
- Modify: `data_pipeline/augmentation_sar.py`
- Modify: `tools/make_processed_yolo_dataset.py`
- Modify: `tests/test_data_engineering_manifests.py`

- [ ] Add tests for sensor-specific parameters, strict missing-OpenCV failure, and backward-compatible denoise aliases.
- [ ] Run the focused tests and verify they fail because processing is still hard-coded and CLAHE silently falls back.
- [ ] Implement shared mode selection and processing, then delegate the dataset tool to it.
- [ ] Rerun focused tests and confirm they pass.

### Task 3: Clean processed outputs and post-generation validation

**Files:**
- Modify: `tools/make_processed_yolo_dataset.py`
- Modify: `tests/test_data_engineering_manifests.py`

- [ ] Add tests that non-empty outputs fail, empty outputs work, image-label stems match, and label bytes match source labels.
- [ ] Run tests and confirm the stale-output test fails under current merge behavior.
- [ ] Add output-directory validation plus image-label and label-hash checks; do not add recursive arbitrary-path deletion.
- [ ] Rerun focused tests and confirm they pass.

### Task 4: Audit image modes and confirmed metadata values

**Files:**
- Modify: `tools/audit_dataset.py`
- Modify: `tests/test_dataset_audit.py`
- Modify: `docs/manifest_schema.md`

- [ ] Add tests for RGB/RGBA/L mode counts, appended manifest columns, sensor-scene counts, and fatal unknown sensor/scene metadata.
- [ ] Run tests and confirm the new expectations fail.
- [ ] Extend audit models, CSV output, and Markdown reporting while preserving existing columns.
- [ ] Rerun focused tests and confirm they pass.

### Task 5: Execute preprocessing in the runtime pipeline

**Files:**
- Modify: `data_pipeline/image_processing.py`
- Modify: `pipeline/controller.py`
- Modify: `tests/test_demo_pipeline.py`

- [ ] Add a detector-spy test proving the strategy-selected preprocessing changes the image received by the detector.
- [ ] Run it and confirm failure because `AgentPipeline` currently skips preprocessing.
- [ ] Add an injectable runtime preprocessor and conservative mappings for legacy planner modes.
- [ ] Rerun pipeline tests and confirm contract compatibility.

### Task 6: Dependencies, artifact metadata, and Chinese handoff documentation

**Files:**
- Create: `requirements-train.txt`
- Modify: `requirements.txt`
- Modify: `README.md`
- Modify: `docs/data_engineering_handoff.md`
- Modify: `docs/data_engineering_report.md`
- Modify: `docs/call_examples.md`
- Modify: `artifacts/yolo_dataset_clahe/split_manifest.csv`
- Modify: `artifacts/yolo_dataset_clahe/augmentation_report.md`

- [ ] Declare the lightweight/runtime and training/CLAHE dependency split.
- [ ] Rebuild the missing CLAHE CSV manifest from its existing JSON and write an honest legacy-artifact report without regenerating images.
- [ ] Update commands, mode/channel findings, denoise alias note, SAR-air coverage gap, and verified 10-epoch metrics.
- [ ] Check all documented paths and commands against the repository.

### Task 7: Full verification

**Files:**
- Modify as needed only when a verification failure identifies an in-scope defect.

- [ ] Run the complete pytest suite and require zero failures.
- [ ] Run all documented tool entry points with `--help` without adding `.` to `PYTHONPATH`.
- [ ] Run a fresh read-only source audit and verify 750 images, 750 labels, 2957 boxes, four classes, no fatal issues, and zero duplicate groups.
- [ ] Verify all three public manifests contain 750 rows.
- [ ] Verify every generated YOLO dataset has exact image-label stem equality and byte-identical labels.
- [ ] Verify source hashes still match `artifacts/data_manifest.csv`.
- [ ] Review `git diff` to ensure no original data or unrelated user files were modified.
