# Incremental Dual-Detector Rescue Report

## Decision

The current six-class incremental candidate emits only classes 4 and 5 on the recovered official base and incremental test runs. The selected rescue path is a fixed class-partition system:

- verified base IR/SAR OM supplies old classes 0-3;
- existing incremental candidate IR/SAR OM supplies new classes 4-5;
- both detectors receive the same resolved-sensor image and request;
- outputs are filtered, merged, and passed through deterministic class-aware NMS;
- official scores remain pending until the organizer evaluator is run.

## Implemented

- `deployment/ascend/partition_detector.py` implements fail-closed dual inference, partition filtering, identity checks, stable warnings, deterministic NMS, and idempotent cleanup.
- `pipeline/ascend_formal.py` accepts explicit old-detector OM paths and builds fused IR/SAR routes only when those paths are supplied.
- `tools/_ascend_submission.py` accepts explicit old-detector paths and versions and validates them before OM loading.
- `configs/competition_acceptance_v4.yaml` binds seven model identities and the `class_partition_v1` policy.
- `deployment/run_fused_fallback.sh` runs the base set, fused base set, and fused incremental set without changing the existing fallback runner.
- The runtime package includes the new detector, runner, and v4 profile and still contains no model bytes.

## Evidence Boundary

The recovered board archive remains immutable rollback evidence. The fused path has passed local component, assembly, acceptance, CLI, and package tests, but it has not yet passed board execution. Do not report its FPS, old-class presence, New-mAP50, or KRR until the three full board runs and the official `evaluate_tzb.py` report exist.

## Board Gates

1. Run `base_model_base_test` with v4 and confirm 240/240 files.
2. Run `incremental_model_base_test` with the same v4 profile and confirm old-class output is present.
3. Run `incremental_model_incremental_test` with the same v4 profile and confirm new-class output is present.
4. Confirm all three reports are full-input and FPS-eligible, and the two fused reports have identical model identities and profile SHA256.
5. Only then compare the generated prediction directories with the official evaluator. Keep the original single-candidate archive as rollback until this gate passes.
