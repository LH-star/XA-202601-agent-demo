# R2 Independent Validation Design

## Context

PR #91 fixed the incremental trainer so all legal R2 labels are retained and old-class output distillation is active. The returned five-epoch diagnostic proves that the new supervision runs on every training step. It does not provide independent validation because the generated Ultralytics data file currently points `train`, `val`, and `test` to the same image list.

The released R2 data contains 100 IR and 40 SAR images. Classes 2, 3, 4, and 5 occur; old classes 0 and 1 do not occur anywhere in R2. An R2 holdout can therefore compare retention for observed old classes 2 and 3 and adaptation for new classes 4 and 5, but it cannot prove full old-class KRR for classes 0 and 1.

## Selected Approach

Create one deterministic 80/20 holdout independently for each sensor route while materializing the official R2 YOLO view. Stratify by sensor, scene, and the exact class-ID set declared by each manifest row. Within each stratum, order samples by a stable SHA256 key derived from the fixed seed and image stem, then allocate exactly 20 percent to validation, with at least one sample on each side.

This is preferred over an unstratified random split, which can lose a rare class signature, and over grouped or k-fold validation, which would make the 40-image SAR route too small or multiply training cost. The split is a model-development holdout, not an organizer score.

## Configuration

Both official Round 1 configs declare:

```yaml
incremental_data:
  validation:
    strategy: stratified_holdout_v1
    fraction: 0.2
    seed: 20260705
```

Official preflight rejects a missing or changed validation policy. Legacy proxy experiments retain their current behavior unless they opt into the validation block.

## Materialized Dataset

The builder creates separate `images/train`, `labels/train`, `images/val`, and `labels/val` trees plus `train_list.txt` and `val_list.txt`. The generated Ultralytics YAML points `train` only to the training list and `val`/`test` to the holdout list. Source images and labels remain unchanged.

The YAML and returned summary record strategy, fraction, seed, train/validation counts, class coverage, and SHA256 hashes for both list files. The builder fails closed if a stratum cannot retain at least one sample on each side, the lists overlap, or either list loses a class that exists in the selected route.

## Training Evidence

Formal training metadata copies the resolved validation evidence from the generated data YAML. This makes the actual train/validation counts and list hashes travel with the candidate rather than relying only on the input config. Existing checkpoint, CUDA, distillation, and preprocessing identity checks remain unchanged.

The five-epoch PR91 diagnostic weights remain diagnostic-only because they were trained before this split existed. New short candidates must be trained from the same registered optimized base weights after the split change. Longer training is considered only after both sensor routes show positive observed-old-class and new-class holdout AP.

## Safety Boundaries

- Only R2 images and labels may enter either side of the split.
- R1 data and official test data remain forbidden for training, validation, early stopping, threshold selection, and candidate ranking.
- Classes 0 and 1 being absent from R2 is recorded as a coverage limitation, not treated as zero AP and not hidden.
- No returned candidate is promoted, exported, converted to OM, or installed on the board until independent validation and the existing handoff gates pass.

## Verification

Tests prove deterministic output, train/validation disjointness, stratified class coverage, independent list paths in the YOLO YAML, failure on undersized strata, official-config enforcement, and metadata propagation. Targeted incremental tests and collaboration-document tests must pass before committing the implementation.
