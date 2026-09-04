# Sensor V1 Fixed-Test Evaluation Design

## Goal

Provide a reproducible offline evaluation command for the frozen `sensor_v1` binary IR/SAR pixel classifier.  The command quantifies routing risk on the existing `base_split_v1` test split without retraining, modifying weights, or changing the Ascend release freeze.

## Scope And Boundaries

- Read `docs/scene_manifest.csv` and require exactly the frozen `test=106` rows.
- Use `sensor_type` only as the offline evaluation target.  The prediction path must use image pixels through the existing `sensor_v1` model and evaluation transform; it must not inspect file names, directories, scene labels, or metadata for prediction.
- Load the existing `artifacts/models/sensor/sensor_v1/model.pth` checkpoint and validate its SHA256 against `model_spec.yaml` before inference.
- Write a deterministic JSON report under the canonical sensor artifact directory.  The report records total samples, accuracy, a fixed `IR,SAR` 2x2 confusion matrix, per-class recall, low-confidence count/rate using the online threshold `0.75`, checkpoint/config/manifest hashes, and model version.
- Do not retrain, export ONNX, modify any model artifact, change data splits, alter board files, or claim a new Ascend result.

## Implementation Shape

Add `scene_understanding/evaluate_sensor.py`, mirroring the existing scene evaluation conventions.  It will construct `MultiModalManifestDataset` with `classification_target_column="sensor_type"`, select only manifest rows with `split == "test"`, apply `build_scene_evaluation_transform()`, and run `build_sensor_model()` in CPU evaluation mode.

The command requires the artifact directory to exist locally.  A clean Git worktree does not contain ignored weights; operators must first restore the verified sensor handoff artifacts or run it from the repository checkout that contains them.  Missing files, manifest drift, unexpected class order, non-finite model probabilities, or a checkpoint hash mismatch are hard failures.

Update `scene_understanding/README.md` so its status distinguishes three facts: the model has been trained/exported and technically validated on Ascend310B4; the AUTO route is deployed as a candidate; its test accuracy is an offline routing metric, not a hidden-test detection score or a model-promotion decision.

## Acceptance Criteria

1. Tests prove that the evaluator selects only test rows, keeps `IR,SAR` class order, and emits a finite report with a 2x2 confusion matrix.
2. Tests prove a checkpoint hash mismatch and a malformed prediction input fail clearly.
3. The CLI runs against the existing sensor artifact and emits `metrics_test.json` without modifying `model.pth`, ONNX, data, or board files.
4. README contains the exact command and no longer states that `sensor_v1` is untrained or not deployed.
