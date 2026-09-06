# GPU Detection Optimization Guide Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create one private, copyable Markdown runbook for training and returning the four validation-only detector optimization candidates from a separate NVIDIA GPU computer.

**Architecture:** The runbook lives in ignored `artifacts/private_guides/`; this tracked plan records its safe boundary. It calls existing repository tools only, preserves `base_split_v1` and formal detectors, and returns candidate directories plus a SHA256 manifest for coordinator-side comparison.

**Tech Stack:** Markdown, PowerShell/Bash, Python 3.10+, PyTorch CUDA, Ultralytics, existing `tools.*` commands.

---

### Task 1: Write the private runbook

**Files:**
- Create: `artifacts/private_guides/gpu_detection_optimization_training_guide.md`

- [x] **Step 1: Add GPU environment preflight**

Document clone/update, virtual environment creation, `detection/requirements.txt` installation, CUDA visibility checks, and a conservative starting override of `--device 0 --batch 4 --workers 2`.

- [x] **Step 2: Add fixed data preparation**

Document `tools.bootstrap_local_data`, raw IR/SAR views, `denoise_light` SAR generation and its separate view. Require coordinator-provided complete R1 raw data only; explain that bootstrap materializes the frozen test split for membership/path/hash integrity, while candidate code never trains, evaluates, decodes, or parses test labels.

- [x] **Step 3: Add four sequential candidate commands**

Include the exact matrix IDs, require a plan preflight, and explain the candidate lock boundary.

```powershell
python -m tools.run_detection_optimization train --matrix detection/configs/detection_optimization_v1.yaml --candidate det_ir_raw_e50_candidate --device 0 --batch 4 --workers 2
```

- [x] **Step 4: Add return-package instructions**

Require each `model.pt` and augmented `metrics.json`; generate SHA256 values; archive exactly the four candidate directories under `artifacts/models/detection_candidates/` with a concise environment report. Prohibit returning raw data, labels, test files, formal detector directories, `runs/`, ONNX/OM, or board artifacts.

- [x] **Step 5: Add coordinator-side comparison**

Document extraction into the same relative candidate root and this command:

```powershell
python -m tools.run_detection_optimization compare --matrix detection/configs/detection_optimization_v1.yaml --output artifacts/experiments/detection_optimization_v1/leaderboard.json
```

Explain that `+0.005` val mAP50 grants manual review eligibility only, never automatic promotion.

### Task 2: Verify the private guide

**Files:**
- Test: `artifacts/private_guides/gpu_detection_optimization_training_guide.md`

- [x] **Step 1: Check required commands and ignored status**

```powershell
$guide = 'artifacts/private_guides/gpu_detection_optimization_training_guide.md'
$required = @('tools.bootstrap_local_data','tools.build_sensor_yolo_views','tools.make_processed_yolo_dataset','tools.run_detection_optimization plan','det_ir_raw_e50_candidate','det_ir_raw_e100_candidate','det_sar_raw_e50_candidate','det_sar_denoise_light_e50_candidate','tools.run_detection_optimization compare')
$missing = $required | Where-Object { -not (Select-String -LiteralPath $guide -SimpleMatch $_ -Quiet) }
if ($missing) { throw "Guide misses: $($missing -join ', ')" }
git check-ignore -q -- $guide
```

Expected: no output and exit code `0`.

- [x] **Step 2: Check the guide carries no local secrets or hard-coded paths**

```powershell
rg -n 'D:\\|/root/|password|token|gho_' artifacts/private_guides/gpu_detection_optimization_training_guide.md
```

Expected: no output.

- [x] **Step 3: Confirm tracked source is clean apart from planning records**

```powershell
git status --short
git diff --check
```

Expected: the private guide is ignored and never staged.

### Task 3: Record the boundary

**Files:**
- Modify: `docs/superpowers/specs/2026-09-06-gpu-detection-optimization-guide-design.md`
- Modify: `docs/superpowers/plans/2026-09-06-gpu-detection-optimization-guide.md`

- [x] **Step 1: State that the generated guide is private**

Record that only the private runbook may be sent to the GPU operator; it must not be linked from public README files or pushed to GitHub.

- [x] **Step 2: Commit only the public design and plan records**

```powershell
git add docs/superpowers/specs/2026-09-06-gpu-detection-optimization-guide-design.md docs/superpowers/plans/2026-09-06-gpu-detection-optimization-guide.md
git commit -m "docs: add gpu detector optimization runbook plan"
```

Expected: the private guide remains untracked.
