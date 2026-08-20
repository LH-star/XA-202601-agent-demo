# Decision V2 OOF Automation Design

## Goal

Provide one reproducible GPU-only command that produces leakage-safe detector reward evidence and one validation-only command that decides whether the Decision v2 candidate can advance to a promotion review.

## Boundaries

- Canonical `train` is the only source of OOF detector training and OOF predictions.
- A deterministic three-fold partition groups by `(sensor_type, scene_label, group)`. A group stays wholly in one fold.
- Canonical `val` is never included in an OOF fold. Two full-train detector candidates predict it once as `held_out_validation`.
- Canonical `test` is rejected before any training, prediction, evidence construction, or policy comparison. The runner never opens `images/test` or `labels/test`.
- The existing formal `det_ir_v1` and `det_sar_v1` configurations, model registry, formal Pipeline, and raw data remain unchanged.
- All experiment data, temporary YOLO list files, weights, predictions, reports, and comparison results live beneath `artifacts/runs/decision_v2_oof/`.

## Components

### `tools/run_decision_v2_experiment.py`

The runner is an offline orchestrator, not a new detector implementation. It uses Ultralytics directly because the formal detector configuration intentionally rejects non-canonical data paths.

1. Validate CUDA availability, `ultralytics`, canonical manifest fields and local train/val image/label hashes.
2. Create three deterministic train-only folds from a temporary filtered manifest and record every fold assignment.
3. For each fold and candidate `det_ir` / `det_sar`, build a temporary YAML plus image lists. Training data includes only the candidate's own sensor from the fold training filenames; prediction covers every unseen fold image, irrespective of its sensor. Ultralytics validation is disabled and the fixed final-epoch `last.pt` is selected, so the unseen fold is never read while its detector is trained.
4. Train two full-train sensor candidates with validation disabled and fixed final-epoch weights, then predict all canonical validation images. Canonical `val` is therefore never used for detector checkpoint selection.
5. Convert both candidates' Ultralytics `xyxy`, `conf`, and `cls` outputs to one strict prediction JSONL. Train records are `cross_fitted` with a fold ID; validation records are `held_out_validation` with no fold ID. Each candidate records its weight SHA256 and exact training-list SHA256.
6. Invoke the existing `decision.build_reward_evidence` and `decision.train_v2` interfaces. The candidate decision output remains `candidate_not_promoted`.

`--dry-run` is the default and writes an auditable plan only. `--execute` enables training. Existing nonempty run roots are rejected unless `--overwrite-artifacts` is supplied. CPU-only machines fail before creating a run root.

### `tools/evaluate_decision_v2.py`

This is a validation-only analogue of the frozen-test ablation utility. It verifies canonical val image/label hashes, computes Scene/Quality once per frame, compares `RuleBasedPlanner` with the candidate decision weight, routes through the two frozen full-train OOF detector weights, and computes local 101-point global mAP50. It writes a comparison JSON and CSV under the same run root.

The report is `candidate_not_promoted` unless the candidate's validation mAP50 is strictly higher than the rule policy. Even then it is only `promotion_review_required`: registry and online Pipeline mutation are outside this automation.

## Required Inputs

- `artifacts/yolo_dataset/` made locally with `tools.bootstrap_local_data` from the restricted source data.
- `docs/base_split_manifest.csv` and `configs/data_split_v1.yaml` from Git.
- GPU-capable PyTorch and the detection environment on the execution machine.
- Formal scene model only when the candidate Decision v2 training and validation comparison are enabled. OOF detector prediction itself does not require it.

## Outputs

```
artifacts/runs/decision_v2_oof/
  plan.json
  folds/
  detector_predictions.jsonl
  detector_predictions.report.json
  decision_v2_evidence.jsonl
  decision_v2_evidence.report.json
  decision_v2_candidate/
  validation_comparison.csv
  validation_comparison.json
```

Every JSON writer uses `allow_nan=False`. Weight and training-list SHA256 values provide provenance. The root `run_report.json` records commands, seed, fold count, data manifest hash, outputs, and status.

## Commands

```powershell
# Validate environment and write the fold/training plan without training.
& ".\.venv\Scripts\python.exe" -m tools.run_decision_v2_experiment `
  --dataset artifacts\yolo_dataset `
  --device 0

# Execute the complete OOF evidence and candidate-training workflow on one GPU.
& ".\.venv\Scripts\python.exe" -m tools.run_decision_v2_experiment `
  --dataset artifacts\yolo_dataset `
  --device 0 `
  --epochs 10 `
  --execute

# Compare the frozen rule route and candidate decision model on canonical val only.
& ".\.venv\Scripts\python.exe" -m tools.evaluate_decision_v2 `
  --dataset artifacts\yolo_dataset `
  --run-root artifacts\runs\decision_v2_oof `
  --device cpu
```
