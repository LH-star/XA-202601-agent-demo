# GPU Detection Optimization Guide Design

## Goal

Provide one operator-facing Markdown runbook for a separate NVIDIA GPU computer
to prepare the fixed R1 data views, train the four Detector Optimization v1
candidates, validate the returned files, and package them for the coordinator.

## Location and Distribution

The runbook is a local, private handoff artifact at:

`artifacts/private_guides/gpu_detection_optimization_training_guide.md`

It is intentionally ignored by Git. It may contain the operator's local paths
and transfer instructions, so it is sent through the team's approved private
channel rather than included in a public GitHub pull request.

## Scope

The runbook will document these exact operations:

- clone or update the repository at the feature branch supplied by the
  coordinator and create a Python environment compatible with CUDA;
- install the repository detection dependencies and verify that PyTorch sees
  the assigned NVIDIA GPU;
- materialize the fixed `base_split_v1` data from the operator's local raw-data
  root, build IR/SAR views, then build the `denoise_light` SAR dataset and its
  view;
- run the four matrix candidates one at a time with the GPU computer's
  `--device`, `--batch`, and `--workers` values;
- validate each candidate's `metrics.json`, model weight, provenance fields,
  and SHA256 before packaging the candidate output directories. The existing
  trainer intentionally permits only these two files in each candidate root;
  no separate `training_report.json` is expected;
- copy only the candidate output directories and a concise environment record
  back to the coordinator, preserving their relative paths under
  `artifacts/models/detection_candidates/`.

## Non-Goals and Safety Boundary

- Do not train on, inspect, evaluate, parse labels from, or report metrics on
  the R1 `test` split. `bootstrap_local_data` still materializes the frozen
  complete split because the optimization preflight verifies test membership,
  path and hash integrity only; it does not decode test images or use them for
  candidate selection.
- Do not overwrite `artifacts/models/detection/det_ir_v1` or
  `artifacts/models/detection/det_sar_v1`.
- Do not export ONNX/OM, change the model registry, benchmark Ascend, or upload
  data or weights to GitHub from the GPU machine.
- Do not run two commands for the same candidate concurrently. A lock indicates
  a current or interrupted run and must be investigated before removal.

## Handoff Contract

The GPU computer returns all four candidate directories unchanged, plus a text
environment report. The coordinator restores them into the same relative
`artifacts/models/detection_candidates/` root, verifies hashes, then runs the
local `compare` command. A val improvement of at least `+0.005` mAP50 makes a
candidate eligible for manual promotion review only; no guide step promotes or
deploys a candidate.

## Acceptance

The guide must use the repository's existing commands and IDs exactly, explain
the expected outputs and common failures, and leave an operator able to send
one self-contained handoff package without exposing raw data, test labels, or
formal resources.
