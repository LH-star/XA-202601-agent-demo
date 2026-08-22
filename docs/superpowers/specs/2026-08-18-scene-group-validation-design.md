# Scene Group Validation Design

## Goal

Provide a deterministic development-only group validation plan for scene-model
candidates. The plan uses only canonical `train` and `val` rows and leaves the
fixed `test` split untouched for one final evaluation after a candidate is
selected.

## Boundary

The feature reads `docs/base_split_manifest.csv` and returns filename-level
fold assignments. It does not train a model, write model weights, alter
`scene_v1`, register a model, or consume image pixels.

## Group Identity

`group` is only a numeric span and repeats in different sequences. A sequence
group is therefore identified by the tuple:

```text
(sensor_type, scene_label, group)
```

Any tuple containing both `test` and development rows is rejected. Test rows
are otherwise excluded from every returned fold.

## Fold Construction

Observed `(sensor_type, scene_label)` strata are independently ordered with a
SHA-256 key derived from the fixed seed. Their composite groups are assigned
round-robin to folds. Every observed stratum must have at least `fold_count`
development groups, so each fold has a validation group for every stratum.

For each fold, returned training and validation filename tuples are sorted,
disjoint, and together cover exactly the canonical development rows.

## Error Handling And Tests

The implementation rejects missing CSV fields, invalid splits, duplicate
filenames, groups crossing test/development boundaries, insufficient stratum
groups, and non-positive fold counts. Tests prove test exclusion, composite
group isolation, deterministic output, full development coverage, and the
cross-boundary rejection.
