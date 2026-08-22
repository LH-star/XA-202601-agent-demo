# Scene Candidate Executor Design

## Goal

Run deterministic, development-only scene-model candidate experiments across
the three group folds and produce an auditable ranking. The fixed test split
remains unread by this feature.

## Candidate Scope

The initial candidates are deliberately small:

- `scene_baseline`: the current training transform.
- `scene_robust_intensity`: the same transform plus bounded brightness and
  contrast jitter for grayscale IR/SAR images.

Neither candidate changes raw data, labels, classes, sensor metadata, the
formal model registry, or Pipeline components.

## Data And Training

The executor obtains composite development folds from
`build_development_group_folds`. It maps only their train/val filenames into
separate training and evaluation datasets, initializes a fresh ResNet18 for
each candidate/fold, and selects that fold's in-memory checkpoint by
validation Macro-F1. Test rows are not loaded into either dataset subset.

## Ranking

Each fold records finite Macro-F1 and `IR_air` recall. Candidate ranking is
deterministic: descending mean Macro-F1, descending minimum-fold Macro-F1,
descending mean `IR_air` recall, then lexical candidate ID. The report names a
development winner only; it never promotes a model or creates `scene_v2`.

## Output

The CLI writes one standard JSON report under caller-selected `artifacts/`
paths. It includes source paths, seed, fold count, candidate IDs, per-fold
metrics, summaries, ranking, and `test_used=false`. A `--dry-run` output
contains the exact fold/candidate plan without training.
