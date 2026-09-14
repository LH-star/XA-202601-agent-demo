# Submission-Ready Pending Official Scoring Design

## Goal

Allow the competition package to be finalized for delivery when the board models, three official prediction sets, and full-path FPS evidence are verified, while the organizer still owns hidden-ground-truth mAP50, New-mAP50, and KRR scoring.

## Problem

The existing final bundle path requires an acceptance profile status of `candidate_ready_for_final_freeze`. That conflates two different facts: the team can submit a complete package, and the organizer has evaluated hidden test labels. The official submission instructions require prediction files before the organizer publishes those metrics, so the current gate prevents a truthful final submission archive.

## Design

Introduce the profile status `submission_ready_pending_official_scoring`.

- It is valid only when every model hash, runtime setting, and three prediction directories are bound to an acceptance profile.
- It permits `tools.build_submission_bundle --final-inputs` to generate and validate the final archive.
- The package manifest explicitly declares `official_metrics_status: pending_organizer_scoring`; it never records invented mAP50, New-mAP50, or KRR values.
- The C0 profile records the seven board OMs, raw IR/SAR runtime processing, the three required result-set names, and C0 board model hashes.
- The existing `candidate_ready_for_final_freeze` status remains valid for a later post-score freeze. Existing pending candidate profiles remain ineligible for final packaging.

## Acceptance Criteria

1. A profile in `candidate_pending_official_metrics` still fails final-package construction.
2. A `submission_ready_pending_official_scoring` profile passes the final acceptance validation only when it contains the required model/runtime/submission bindings.
3. The generated ZIP declares that official metrics are pending and contains no ground-truth files.
4. The final bundle validator accepts the new truthful submission status and continues to reject unsafe, incomplete, or hash-mismatched packages.
5. C0's profile uses only the validated board OM SHA256 values and the exact result-set names required by the organizer.

## Non-goals

- Estimating hidden-label metrics.
- Changing any trained model, ONNX export, OM binary, or board prediction.
- Replacing external submission materials: registration form, PPT, video, real entry identifier, and contact details.
