# Detection Performance Optimization v1 Design

## Objective

Improve the base IR/SAR detector candidates before the official hidden test is
released, while preserving the current frozen models and avoiding test-set
tuning. The first optimization round focuses on the highest-confidence gap in
the current system: both formal detectors use YOLOv8n with only 10 training
epochs.

This round produces reproducible candidate training plans and validation-only
comparison evidence. It does not promote a model, change the model registry,
replace an ONNX/OM file, or modify the Ascend 310B4 release.

## Current Evidence

- `det_ir_v1`: frozen R1 test mAP50 `0.821255`, trained for 10 epochs.
- `det_sar_v1`: frozen R1 test mAP50 `0.816382`, trained for 10 epochs.
- Full anonymous Ascend pipeline: `9.760134 FPS` with the current frozen model
  set.
- Raw remains the default preprocessing path. Earlier denoise experiments only
  justify a SAR denoise-light candidate, not a global default.
- The R1 test split has already been used for formal evidence and must not be
  used for candidate selection or threshold tuning.

## Considered Approaches

1. **Conservative YOLOv8n candidate matrix (selected).** Keep architecture and
   image size fixed, vary training duration and one justified SAR preprocessing
   candidate. This isolates whether under-training is the main limitation and
   preserves the best chance of retaining board FPS.
2. **Grouped cross-validation first.** Provides stronger uncertainty estimates,
   but multiplies GPU training cost before establishing whether longer training
   gives a meaningful gain.
3. **Larger detector or ensemble.** May improve accuracy, but changes deployment
   cost and risks reducing the already measured full-path FPS. It is deferred
   until YOLOv8n improvements are exhausted.

## Candidate Matrix

The first round contains exactly four independently named candidates:

| Candidate | Sensor | Input | Epochs | Purpose |
|---|---|---|---:|---|
| `det_ir_raw_e50_candidate` | IR | raw | 50 | Test whether the 10-epoch IR model is under-trained |
| `det_ir_raw_e100_candidate` | IR | raw | 100 | Measure whether additional training improves validation mAP50 |
| `det_sar_raw_e50_candidate` | SAR | raw | 50 | Establish a longer-training SAR reference |
| `det_sar_denoise_light_e50_candidate` | SAR | denoise_light | 50 | Test the only preprocessing direction supported by earlier evidence |

All candidates retain YOLOv8n, `imgsz=640`, seed `20260705`, class order from
the canonical dataset configuration, and sensor-specific data views. Artifact
and run names contain `candidate`; they cannot collide with `det_ir_v1` or
`det_sar_v1`.

## Data Boundary

- Base candidates train only on canonical R1 `train` rows.
- Model selection uses only canonical R1 `val` rows: IR `77`, SAR `27`.
- The R1 `test` split is only membership, path and SHA256 integrity checked.
  Test images are not decoded, and test labels and metrics never affect
  training, scoring, eligibility or ranking. Reports record this distinction
  as `test_used=false` and `test_integrity_checked=true`.
- The denoise-light dataset is generated as a new artifact and preserves the
  canonical split and labels. It never overwrites raw images.
- IR and SAR are independent modalities. No pairing, synchronized augmentation,
  or cross-modal fusion is introduced.
- R2 incremental data is outside this first optimization round. Its grouped
  cross-validation will be a separate change so that base and incremental
  evidence cannot be mixed accidentally.

## Components

### Candidate Matrix

Add one YAML matrix at `detection/configs/detection_optimization_v1.yaml`. It
references the two existing formal configs and declares only candidate-owned
overrides: candidate ID, sensor, process version, data path, epochs, run name
and artifact directory. It also records portable execution defaults (`device=0`,
`batch=8`, `workers=4`), which the CLI may explicitly override for a different
GPU without changing candidate identity. Keeping one matrix avoids duplicating the frozen YOLO
input/output contract four times.

The optimization module first loads the referenced formal config with the
existing strict `load_experiment_config()`, then constructs an isolated
`DetectionExperimentConfig` using validated candidate overrides. It calls the
existing `train_detector()` implementation, so training and metric collection
are reused without weakening the formal config loader. Training validates and
decodes the canonical train/val images for native-size integrity, while the
test split remains limited to membership, path and SHA256 checks. Evaluation
and export retain their stronger all-split image validation. Candidate configs
are not accepted by `python -m detection.train`.

### Optimization Plan Validator

Add a small project-owned tool that loads the candidate matrix and
performs a read-only preflight:

- candidate IDs, output roots, and run names are unique;
- all configs use `base_split_v1`, seed `20260705`, YOLOv8n and `imgsz=640`;
- IR configs use only the canonical IR view;
- SAR raw and denoise-light configs use their declared SAR views;
- no candidate output resolves inside a formal model directory;
- no command references the frozen test evaluator.

The tool exposes explicit `plan`, `train --candidate <id>`, and `compare`
operations. `plan` emits a strict JSON execution plan under `artifacts/`,
including exact commands and configuration hashes. No training occurs without
the `train` operation and an exact candidate ID.

### Validation Leaderboard

Add a second read-only operation that first repeats full dataset preflight, then
consumes each candidate's training `metrics.json`, verifies `split == "val"`,
sensor identity, candidate ID, configuration hash, base-manifest hash, weight
hash, effective execution settings, exact dataset evidence and finite values,
then writes a strict JSON leaderboard under `artifacts/`.

Candidates are ranked independently per sensor by validation mAP50. The report
also records precision, recall and mAP50-95. It makes no registry or Pipeline
change and uses status `candidate_comparison_complete`, never `promoted`.
Metrics are parsed losslessly as decimal values and remain decimal through the
`0.005` eligibility decision; only the final strict-JSON report converts them
to finite standard JSON numbers.

## Selection Gate

A candidate becomes eligible for a later promotion review only when:

1. its validation mAP50 exceeds the corresponding frozen model's validation
   mAP50 by at least `0.005`;
2. all provenance and finite-value checks pass;
3. its run used the declared canonical sensor view;
4. the R1 test split was used only for membership, path and hash integrity
   checks, never for training or candidate selection.

Eligibility is not promotion. A separate later review must perform the one-time
test evaluation, ONNX parity, Ascend OM conversion, semantic parity and board
benchmark before replacing any formal resource.

## Failure Handling

- Missing datasets or metrics fail before any comparison is written.
- Candidate training owns an exclusive cross-process lock at
  `artifacts/optimization_locks/<candidate_id>.lock`, created atomically and
  held from before full preflight through training, provenance writing,
  rollback and lock release. Lock paths and parents must remain non-link,
  non-reparse paths outside formal, candidate and run outputs.
- An existing lock fails closed without inspecting or deleting candidate
  artifacts. A stale lock is removed manually only after the operator has
  established that no process owns that exact candidate operation; recovery
  removes only the exact lock file, never candidate or run artifacts, and does
  not infer ownership from PID liveness.
- Exact candidate run and artifact directories must not exist before training;
  candidate training never overwrites either location.
- A failed dispatched run removes only newly created, exact expected candidate
  run and artifact directories after verifying they remain non-link,
  non-reparse paths beneath their approved parents. Unsafe or failed cleanup is
  reported together with the original failure, and arbitrary trainer-returned
  paths are never cleanup targets.
- Trainer result paths must lexically equal the expected candidate artifact
  paths. Aliases, symlinks, reparse points and unexpected artifacts are hard
  failures.
- A mismatched split, sensor, model ID, config hash or weight hash is a hard
  error.
- NaN and Infinity are rejected before serialization; final JSON uses
  `allow_nan=False`.
- `plan` may report candidate artifacts as missing before training. `compare`
  requires all four candidate results and the two formal baselines; it fails
  closed when any required metrics are missing, so an incomplete matrix can
  never produce a promotion-eligible ranking.

## Testing

Tests will cover configuration uniqueness, immutable formal paths, forbidden
test references, deterministic plan output, strict JSON, missing/malformed
metrics, provenance drift, non-finite values, per-sensor ranking, and the
`+0.005` eligibility gate. Existing detection experiment tests remain the source
of truth for training, split validation and artifact writing.

## Deliverables

- One four-entry candidate matrix that reuses the two strict formal configs.
- A deterministic validation-only execution plan and preflight command.
- A validation leaderboard command with auditable eligibility reasons.
- Focused tests and a short update to the detection module instructions.
- No trained weights or generated datasets committed to Git.
