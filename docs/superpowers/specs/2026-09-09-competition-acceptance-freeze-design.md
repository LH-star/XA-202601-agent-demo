# Competition Acceptance Freeze Design

## Goal

Turn the existing Ascend submission, benchmark, and release-verification utilities into one auditable candidate workflow without declaring any current candidate as the final competition model.

## Scope

The workflow covers four controls:

1. A versioned candidate profile records the pre-increment and post-increment detector choices, their separate hashes and class counts, routing policy, confidence/NMS thresholds, sensor resolution policy, and expected output format.
2. Directory predictions for the pre-increment and post-increment systems are written to separate roots with metadata so the future official KRR and New-mAP tools can consume or compare them without guessing which model produced a file.
3. Full-FPS evidence records the actual input directory, output directory, warmup count, measured frame count, model profile, input inventory, and timing scope. A repeated-input benchmark is labelled development-only; official evidence must process every image in the supplied directory once according to the organizer's final procedure.
4. Candidate metadata records `base_train_mode`, `incremental_train_mode`, and `runtime_mode` separately. New optimized-base incremental output directories are unique and must not overwrite current six-class candidates. A legacy package with no preprocessing field is admitted with an explicit `legacy_inferred_raw` warning; an explicit conflicting declaration is rejected.

## Chosen Design

Add one small `configs/competition_acceptance_v1.yaml` profile rather than a second deployment framework. It describes a `base` and `incremental_candidate` state and is intentionally marked `candidate_pending_official_metrics`.

Add a focused Python helper in `deployment/acceptance.py` to parse and validate the profile, create an immutable run manifest, and validate a prediction/report layout. The existing Ascend CLI tools will accept `--acceptance-profile`, emit its run manifest alongside their existing JSON, and retain their direct argument interface for board-side troubleshooting.

Add explicit `base_model.preprocessing_mode`, `preprocessing.mode`, and `preprocessing.runtime_mode` to the incremental configurations and use separate `round_1_optimized_base` output roots. `data_config.py` materializes the selected increment-training transform only in its isolated proxy dataset; R2 source images and labels remain untouched.

## Data And Error Rules

- Incremental training authorization is based on manifest stage and class filtering: only explicit `incremental_round_N` entries can enter training. It does not infer authorization from a path string such as `R1` or `R2`.
- Prediction roots must be distinct from each other and from the input root. `run_ascend_submission` creates same-relative-name YOLO confidence files; empty prediction files are valid.
- Each run manifest is JSON encoded with `allow_nan=False`, includes the profile SHA256, and identifies whether it is `base` or `incremental_candidate`.
- A profile cannot label itself `final`. It declares separate prediction namespaces for base and candidate states; the execution helper refuses an input/output overlap and refuses an existing non-empty output root.
- The acceptance profile stores `training_provenance` per sensor. It permits a SAR base trained with `denoise_light` to produce an R2 candidate trained and run with `raw`, because those are distinct lifecycle stages. The runtime mode must match the candidate's declared provenance.

## Verification

Tests will first establish that an invalid profile, overlapping prediction roots, incompatible runtime provenance and legacy packages fail or warn as appropriate. Passing tests will demonstrate valid profile manifests and metadata-aware directory prediction reports. Existing Ascend submission and benchmark CLI tests will ensure the optional profile integrates without changing their current direct-argument behavior.

## Non-Goals

- No claim of official mAP50, KRR, or New-mAP before the organizer supplies the test set and scoring program.
- No automatic model promotion, OM replacement, or board-side overwrite.
- No pipeline parallelism or changes to the current full-frame sequential benchmark semantics.
