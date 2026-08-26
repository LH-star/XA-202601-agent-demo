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
