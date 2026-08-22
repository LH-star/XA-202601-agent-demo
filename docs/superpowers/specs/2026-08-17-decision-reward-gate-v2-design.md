# Decision Reward Gate v2 Design

## Goal

Add an offline, leakage-safe boundary for future learned decision policies.  It
will accept only detector reward evidence that can legitimately supervise a
policy, and will make an explicit promotion decision before any frozen-test
evaluation occurs.

## Why This Is Needed

`decision_v1` routes known IR/SAR metadata to the matching detector expert.
It is a valid deployable decision model, but it does not establish a detection
gain.  Training a new decision model from detector predictions made on the
same images used to train those detectors would produce optimistic labels and
would not be credible evidence of a policy improvement.

## Alternatives Considered

1. Train directly from detector predictions on detector training images.
   This is quick but invalid for promotion because the reward labels are
   in-sample.  Rejected.
2. Tune a global threshold on validation data only.  This is valid as a small
   detector calibration experiment, but does not provide training examples for
   a scene/quality-aware decision model.  Keep as a separate detector task.
3. Use cross-fitted detector predictions for train policy labels and a held-out
   validation reward set for policy selection.  This keeps detector fitting,
   decision fitting, validation selection, and final test reporting separate.
   Selected.

## Scope

This change creates the contract and validation gate for reward evidence.  It
does not retrain K detector folds, modify detector weights, claim a new mAP50,
or replace the current `RuleBasedPlanner` fallback.

The later reward producer must run each candidate detector on out-of-fold
images and record per-frame utility derived offline from YOLO labels.  The
online `DecisionEngine` continues to consume only `SceneResult` and
`QualityResult`; labels, detections, rewards, and evidence provenance never
enter the online Pipeline.

## Data Flow

```text
detector fold predictions + offline labels
  -> DecisionRewardEvidence (train, cross_fitted only)
  -> decision policy training
  -> DecisionRewardEvidence (val, held_out_validation only)
  -> policy selection / promotion gate
  -> one frozen test evaluation outside this component
```

## Data Model And Rules

`DecisionRewardEvidence` contains a frame identity, split, candidate detector
IDs, finite utility values in `[0, 1]`, the selected highest-utility candidate,
and an evidence source.

- Allowed splits are only `train` and `val`; `test` and `incremental` are
  rejected.
- `train` evidence must use `cross_fitted` provenance.
- `val` evidence must use `held_out_validation` provenance.
- Candidate IDs must be non-empty snake_case strings and values must be finite
  scores in `[0, 1]`.
- Equal rewards resolve deterministically by lexicographic candidate ID, so
  records and tests are reproducible.
- A promotion report is valid only when it sees non-empty train and validation
  evidence, one consistent candidate set, and no duplicate frame IDs.
- The gate reports the validation mean utility for each candidate and chooses
  the deterministic best candidate.  It does not evaluate test data and does
  not update model weights.

## Error Handling

Invalid evidence raises `DecisionRewardError` with an actionable reason:
wrong split/provenance pair, missing candidate, non-finite score, inconsistent
candidate set, or duplicate frame ID.  There is no implicit conversion from
test evidence to validation evidence and no fallback to in-sample labels.

## Tests

Tests will be written before implementation and cover valid cross-fitted plus
validation evidence, deterministic ties, each split/provenance rejection,
duplicate identities, candidate-set drift, and confirmation that no promotion
API accepts a test split.

## Integration Boundary

This component stays in `decision/`.  It does not change Contracts v1,
`DecisionEngine.plan`, `PipelineController`, detector interfaces, canonical
splits, original images, or labels.  A subsequent task can add a CLI that
produces valid records only after detector fold artifacts exist.
