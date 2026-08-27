# XA-202601 Overall Design Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate a polished Chinese Word report from the official template using only verified XA-202601 repository evidence, with placeholders for unknown team identity and explicit boundaries around external blockers.

**Architecture:** Use a task-local `python-docx` builder to copy the official template, retain its A4 cover and style definitions, replace the cover placeholders, and rebuild the abstract, TOC, six chapters, references, and team appendix. Read tracked JSON/Markdown evidence directly, generate four report diagrams as local QA assets, then validate structure and render every page through Microsoft Word PDF export plus Poppler PNG rasterization.

**Tech Stack:** Python 3.11, python-docx, Pillow, OOXML fields, Microsoft Word COM export, Poppler `pdftoppm`, pytest-style structural assertions.

---

### Task 1: Freeze report facts and template boundaries

**Files:**
- Read: `D:/Documents/LH/PyTorch/附件2-总体方案设计报告模板.docx`
- Read: `docs/metrics/*.json`
- Read: `docs/data_engineering_report.md`
- Read: `README.md`
- Create: `artifacts/overall_design_report/report_facts.json`

- [ ] **Step 1: Extract the template structure**

Record A4 size, margins, cover paragraph, styles, footer page field, abstract/TOC/main/appendix boundaries and all template instruction text that must be removed.

- [ ] **Step 2: Build a strict fact snapshot**

Write `report_facts.json` with these top-level keys:

```json
{
  "base_data": {},
  "scene_v1": {},
  "det_ir_v1": {},
  "det_sar_v1": {},
  "decision": {},
  "incremental_round_1": {},
  "deployment": {},
  "readiness": {}
}
```

Copy values from tracked evidence without recalculation. Reject non-finite JSON values. Do not include local absolute artifact paths or weight files.

- [ ] **Step 3: Verify the frozen facts**

Run a structural assertion script and require:

```text
base images=750, boxes=2957, IR=540, SAR=210
base split=540/104/106
scene test=106, accuracy=0.7830188679, macro_f1=0.7784725159
det_ir test=83, mAP50=0.8212552601
det_sar test=23, mAP50=0.8163819628
incremental images=140, IR=100, SAR=40, official metrics=not_measured
readiness internal=9 passed, external blockers=3
```

### Task 2: Build report diagrams and document generator

**Files:**
- Create: `artifacts/overall_design_report/build_report.py`
- Create: `artifacts/overall_design_report/figures/*.png`
- Create: `docs/XA-202601总体方案设计报告.docx`

- [ ] **Step 1: Implement template-preserving document setup**

Copy the source template, preserve its first cover paragraph and section properties, remove the remaining example body, replace `XXXXXX` with `XA-202601`, replace `校徽` with `【校徽待填写】`, and fill school/team/adviser/date lines with `【待填写】` except the date `2026 年 8 月 26 日`.

- [ ] **Step 2: Implement reusable Word helpers**

Create focused helpers for Chinese fonts, numbered headings, body paragraphs, captions, fixed-width tables, callout boxes, page breaks, page numbers, TOC field insertion, and references. All tables must have explicit column/cell widths and repeat their header row.

- [ ] **Step 3: Generate four diagrams**

Create 1600×900 PNG figures using Microsoft YaHei or SimHei:

1. offline/online two-chain system architecture;
2. Contracts v1 single-frame Pipeline interaction;
3. canonical data engineering and split flow;
4. PT→ONNX→OM/ACL deployment path with completion boundary.

Use blue for verified repository implementation, gray for reference/fallback, and amber for external validation. Do not mark OM/ACL/310B as completed.

- [ ] **Step 4: Author the complete report**

Generate the cover, abstract, keywords, dynamic TOC, six main chapters, references, and team appendix. Include the exact metric tables from Task 1, explain limitations next to each result, and use `【待填写】` only for identity information.

- [ ] **Step 5: Save the DOCX**

Write only the final report to `docs/`; keep generated figures and build script under ignored `artifacts/overall_design_report/`.

### Task 3: Validate content and claims

**Files:**
- Verify: `docs/XA-202601总体方案设计报告.docx`
- Create: `artifacts/overall_design_report/validation.json`

- [ ] **Step 1: Run structural validation**

Open the DOCX with `python-docx` and assert:

```text
all six chapter headings exist
at least four inline figures exist
at least eight tables exist
the document contains XA-202601 and all frozen metrics
the document contains exactly the three external blocker IDs
XXXXXX and every template instruction sentence are absent
team identity placeholders remain present
```

- [ ] **Step 2: Run claim-boundary validation**

Assert that the report includes `not_measured`/“未测量” for official incremental metrics, `ATC executed=false`, `OM generated=false`, and states that CPU ONNX Runtime is not Ascend 310B evidence.

- [ ] **Step 3: Record validation output**

Write page-independent structural results and the DOCX SHA256 to `validation.json`. Keep this QA file under `artifacts/`.

### Task 4: Render and visually inspect every page

**Files:**
- Create: `artifacts/overall_design_report/render/report.pdf`
- Create: `artifacts/overall_design_report/render/page-*.png`
- Modify: `docs/XA-202601总体方案设计报告.docx` if defects are found

- [ ] **Step 1: Export with Microsoft Word**

Open the DOCX invisibly through Word COM, update all fields and the TOC, save, and export PDF. Always close the document and Word process in `finally` handling.

- [ ] **Step 2: Rasterize all pages**

Run Poppler at 120–150 DPI and verify that one PNG exists per PDF page.

- [ ] **Step 3: Inspect every page**

Review each PNG for clipped text, overlapping objects, broken tables, awkward page breaks, missing glyphs, orphan headings, empty pages, incorrect page numbers and stale TOC entries.

- [ ] **Step 4: Fix and rerender**

Apply layout changes through the builder, regenerate the DOCX, repeat structural validation, Word export and all-page inspection until no visible defects remain.

### Task 5: Final verification and delivery

**Files:**
- Verify: `docs/XA-202601总体方案设计报告.docx`

- [ ] **Step 1: Run final structural validation**

Require all Task 3 assertions to pass and compute a final SHA256 after the last Word save.

- [ ] **Step 2: Re-run collaboration documentation tests**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_collaboration_docs.py -p no:cacheprovider
```

Expected: all tests pass.

- [ ] **Step 3: Audit Git scope**

Run `git status --short` and `git diff --check`. Confirm the commit contains only the approved design/plan and final DOCX, not the template, PDF, PNG previews, raw data, model weights, ZIP files or local QA artifacts.

- [ ] **Step 4: Commit the report**

```text
docs: add XA-202601 overall design report
```

### Task 6: Freeze the user-edited report and add revision assertions

**Files:**
- Modify: `docs/XA-202601总体方案设计报告.docx`
- Create: `artifacts/overall_design_report_revision/content_validation.json`

- [ ] **Step 1: Verify the editing baseline**

Open the DOCX with `python-docx` and require the six member names `李楠、朱锦钊、朱捷斐、吕娇、周文欣、李秋梦` before making any change. Compute and record the baseline SHA256 so the user-edited file can be distinguished from the previous generated report.

- [ ] **Step 2: Run revision assertions before editing**

Require the current report to contain the old phrases below, proving that the intended edit locations still exist:

```text
不能通过读取文件名提升指标
开展不读取文件名的困难样本分析
不从文件名直接产生正式结果
```

Also locate the team-table row whose first cell is `李秋梦`. Abort without saving if the names or edit anchors do not match.

- [ ] **Step 3: Record the pre-edit result**

Write `content_validation.json` under `artifacts/` with the baseline SHA256, all matched paragraph/table anchors and `pre_edit_ok=true`. Do not track this QA artifact.

### Task 7: Apply the approved local content revision

**Files:**
- Modify: `docs/XA-202601总体方案设计报告.docx`

- [ ] **Step 1: Replace the scene-input rationale**

State that online inference accepts image pixels and trusted Contracts v1 fields; filenames are offline data-governance metadata rather than model features. Explain that constructing `air/sea/urban/forest` from filename fragments creates target leakage, invalidates evaluation and fails when the official test set masks identifying filename information. Require formal scene results to come from pixel-derived logits/softmax.

- [ ] **Step 2: Replace difficult-sample wording**

State that offline error analysis may use filenames only to locate records. It must not use them as a training feature or online decision input; the analysis should use confusion matrices, confidence distributions and representative image crops to diagnose IR air/sea confusion.

- [ ] **Step 3: Strengthen adjacent engineering rationale**

Explain that optional `transform` avoids double normalization across the shared Dataset, PT/ONNX wrappers and deployment backends; group split limits neighboring-frame leakage; immutable raw plus separate processed candidates preserves sample identity, rollback and fair comparison.

- [ ] **Step 4: Update Li Qiumeng's role without overstating deployment**

Change the team row to:

```text
负责模块：GPU 训练计算、deployment
主要交付：Decision v2 与 IR/SAR 增量 Round 1 GPU 计算；训练日志、指标、权重、环境版本、SHA256 和交接包回传；ONNX 检查及 ATC/OM/ACL、310B 部署准备
```

Add a short explanation that model promotion remains controlled by fixed validation gates and registry approval, while OM/ACL/310B results remain pending target hardware.

- [ ] **Step 5: Preserve identity and formatting**

Do not alter any member name, chapter order, figure, table count, style definition, page settings or external-blocker status. Save back to the same DOCX path.

### Task 8: Validate, render and commit the revision

**Files:**
- Verify: `docs/XA-202601总体方案设计报告.docx`
- Modify: `artifacts/overall_design_report_revision/content_validation.json`
- Create: `artifacts/overall_design_report_revision/render/report.pdf`
- Create: `artifacts/overall_design_report_revision/render/page-*.png`

- [ ] **Step 1: Run post-edit content assertions**

Require all six member names and these terms: `输入契约、标签泄漏、匿名化、logits、softmax、GPU、Decision v2、增量 Round 1、SHA256` and `310B`. Require the three old phrases from Task 6 to be absent. Confirm that official incremental metrics and real 310B measurements remain explicitly pending.

- [ ] **Step 2: Update Word fields and render**

Use Microsoft Word COM to update fields and the TOC, save the DOCX, export PDF, and rasterize every page with Poppler. Reopen the saved DOCX and repeat the post-edit assertions because Word may rewrite package XML.

- [ ] **Step 3: Inspect every page**

Check every rendered page for overlap, clipping, blank pages, broken tables, missing Chinese glyphs, stale TOC entries and awkward page breaks. Fix only affected paragraphs or table widths, then rerender until clean.

- [ ] **Step 4: Run repository verification**

Run the complete test suite with the project virtual environment, followed by `git diff --check` and `git status --short`. Expected result: all existing tests pass and only the approved spec, plan and DOCX are changed or committed.

- [ ] **Step 5: Commit the revised report**

```powershell
git add -f docs/XA-202601总体方案设计报告.docx
git commit -m "docs: strengthen report rationale and GPU role"
```
