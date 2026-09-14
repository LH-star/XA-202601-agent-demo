# Final Submission Assembly

Use this procedure after the organizer's submission identity and the team's external materials are available. The C0 profile is submission-ready, but it deliberately states that hidden-label mAP50, New-mAP50, and KRR are pending organizer scoring.

## Required External Files

Put these files outside the Git checkout or under the ignored `artifacts/` directory:

1. Completed registration form.
2. Technical presentation in `.ppt` or `.pptx` format.
3. Board demonstration video in `.mp4`, `.avi`, or `.mov` format.
4. C0 board run log, NPU monitor log, and board-information text file.
5. The seven OM files actually used for the C0 result archive.

The C0 incremental OMs must match these hashes before packaging:

```text
det_ir_c0_50_selected_candidate.om
c7244257f4c0fffef193f948a3effd0c3e323c1ee00b2cab9a139207cb435d6c

det_sar_c0_50_selected_candidate.om
907ee145293e4c8e2173ea87afe39bab858ee320c9490bbce2facabb3cd95c38
```

## Fill the Manifest

Copy `configs/final_submission_inputs.c0_50.template.json` to an ignored location, for example:

```powershell
$root = "D:\Documents\LH\PyTorch\plan"
$inputs = "$root\artifacts\official_submission\20260914\c0_50\final_submission_inputs.json"
Copy-Item "$root\configs\final_submission_inputs.c0_50.template.json" $inputs
notepad $inputs
```

Replace all `待填写...` and `D:/path/to/...` values. Keep `fps_label` as `10.08` unless the chosen benchmark evidence changes. Do not add test ground truth or training data to this manifest.

Use these existing paths without changing their three result-set roles:

```text
artifacts/official_submission/20260914/c0_50/submission_draft/待填作品编号_FPS指标10.08/基础模型-基础测试集推理结果
artifacts/official_submission/20260914/c0_50/submission_draft/待填作品编号_FPS指标10.08/增量模型-基础测试集推理结果
artifacts/official_submission/20260914/c0_50/submission_draft/待填作品编号_FPS指标10.08/增量模型-增量测试集推理结果
```

## Build and Verify

Run from a clean checkout at commit `150adc9` or a newer descendant:

```powershell
$root = "D:\Documents\LH\PyTorch\plan"
& "$root\.venv\Scripts\python.exe" -m tools.build_submission_bundle `
  --repo-root $root `
  --final-inputs "$root\artifacts\official_submission\20260914\c0_50\final_submission_inputs.json" `
  --output-dir "$root\artifacts\official_submission\20260914\c0_50\final_delivery" `
  --build-date 20260914
```

The command rejects placeholders, missing materials, wrong OM hashes, incomplete predictions, unsafe result directories, and ground-truth leakage. A successful archive contains:

- the official three result directories under `作品编号_FPS指标10.08`;
- FPS proof, seven bound OM files, source code, execution guide, report, PPT, registration form, video, and data-set description;
- `PACKAGE_MANIFEST.json` and `SHA256SUMS.txt`;
- `official_metrics_status: pending_organizer_scoring`.

The outer ZIP name is automatically created as `申报单位_申报人_作品名称_联系电话.zip`, matching the submission instruction. Send only that verified final ZIP.
