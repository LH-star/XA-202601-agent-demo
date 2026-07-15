# CLI Documentation and Verification Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every public tool executable through both documented invocation styles, replace obsolete pipeline pseudocode, and prove the complete hardening change against tests and the read-only real-data audit.

**Architecture:** Add a small, explicit repository-root bootstrap only when a tool is executed as a file, leaving normal module imports unchanged. Treat executable documentation and the final verification matrix as first-class acceptance gates.

**Tech Stack:** Python 3.10+, argparse, subprocess, pathlib, pytest, Markdown.

---

## File Map

- Modify public scripts in `tools/`: direct-file import compatibility and typed CLI failures.
- Create `tests/test_tool_entrypoints.py`: subprocess smoke tests for both invocation styles.
- Modify `docs/call_examples.md`: real Contracts v1 pipeline example and strict data-tool notes.
- Modify `README.md`, `data_pipeline/README.md`, `docs/manifest_schema.md`, and `docs/model_integration_guide.md`: compatibility and traceability changes.
- Modify `tests/test_collaboration_docs.py`: enforce public API examples and resource fields.
- Final verification touches no production files.

### Task 1: Support direct and module-style tool entry points

**Files:**
- Modify: `tools/audit_dataset.py`
- Modify: `tools/bootstrap_local_data.py`
- Modify: `tools/build_incremental_manifest.py`
- Modify: `tools/build_scene_manifest.py`
- Modify: `tools/make_processed_yolo_dataset.py`
- Modify: `tools/prepare_yolo_dataset.py`
- Modify: `tools/run_demo.py`
- Modify: `tools/run_pipeline_v1.py`
- Create: `tests/test_tool_entrypoints.py`

- [ ] **Step 1: Write the failing subprocess matrix**

Create:

```python
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    "audit_dataset",
    "bootstrap_local_data",
    "build_incremental_manifest",
    "build_scene_manifest",
    "make_processed_yolo_dataset",
    "prepare_yolo_dataset",
    "run_demo",
    "run_pipeline_v1",
]


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("style", ["module", "script"])
def test_public_tool_help_works_from_repository_root(tool: str, style: str):
    command = (
        [sys.executable, "-m", f"tools.{tool}", "--help"]
        if style == "module"
        else [sys.executable, str(ROOT / "tools" / f"{tool}.py"), "--help"]
    )

    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()
```

- [ ] **Step 2: Run the matrix and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_tool_entrypoints.py
```

Expected: direct execution FAILS for scripts that import `common`, `data_pipeline`, or `tools` before the repository root is on `sys.path`.

- [ ] **Step 3: Add the direct-execution bootstrap to each public script**

After `from __future__ import annotations` and before project imports, ensure the standard-library imports include `sys` and `Path`, then add:

```python
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

Place this block before imports from `common`, `data_pipeline`, `pipeline`, or `tools`, and remove any duplicate later `sys`/`Path` imports. Do not run the path mutation branch during `python -m tools.<name>` imports.

- [ ] **Step 4: Standardize data CLI error boundaries**

For CLIs that call strict data functions, catch typed failures at `main()`:

```python
except (AgentError, OSError, ValueError) as exc:
    print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
    return 2
```

Import `AgentError` from `common.errors`. Do not catch programmer errors such as `AssertionError` or arbitrary `Exception`.

- [ ] **Step 5: Run the CLI matrix and existing CLI tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_tool_entrypoints.py tests/test_demo_cli.py tests/test_pipeline_v1_cli.py
```

Expected: all selected tests PASS.

- [ ] **Step 6: Commit CLI compatibility**

```powershell
git add tools tests/test_tool_entrypoints.py
git commit -m "fix: support public tool script entrypoints"
```

### Task 2: Replace obsolete pipeline pseudocode and document strict behavior

**Files:**
- Modify: `docs/call_examples.md:85-123`
- Modify: `README.md:132-148`
- Modify: `data_pipeline/README.md`
- Modify: `docs/manifest_schema.md`
- Modify: `docs/model_integration_guide.md`
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Write failing executable-documentation assertions**

Add:

```python
def test_call_examples_use_real_v1_pipeline_api():
    content = (ROOT / "docs/call_examples.md").read_text(encoding="utf-8")
    required = [
        "load_v1_image_input",
        "build_v1_demo_pipeline",
        ".run(item",
        "PipelineResult",
        "参考基线",
    ]
    assert not [term for term in required if term not in content]
    assert "scene_model.predict" not in content
    assert "decision_model.select_strategy" not in content
    assert "detector.predict" not in content


def test_resource_docs_require_version_and_reproduce_command():
    for name in ["README.md", "docs/model_integration_guide.md"]:
        content = (ROOT / name).read_text(encoding="utf-8")
        assert "`version`" in content
        assert "`reproduce_command`" in content
        assert "显式 `model_version`" in content
```

- [ ] **Step 2: Run documentation tests and verify RED**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k "real_v1_pipeline or resource_docs"
```

Expected: FAIL because the current call example uses private `predict()` methods and dictionary results.

- [ ] **Step 3: Replace the pseudocode with an executable public-API example**

Use this example:

```python
from common.contracts import PipelineResult
from pipeline.controller import build_v1_demo_pipeline, load_v1_image_input

item = load_v1_image_input(r"D:\path\to\one_ir_or_sar_image.png")
pipeline = build_v1_demo_pipeline(class_count=4)
result: PipelineResult = pipeline.run(item, trace_id="local-example")

print(result.scene.scene_label.value)
print(result.requested_detector_id, result.resolved_detector_id)
print(result.detections.boxes)
print(result.warnings)
```

State immediately below it that the components are reference baselines for integration and do not represent trained model accuracy or Ascend measurements.

- [ ] **Step 4: Document intentional stricter behavior**

Update data documentation to state:

- processed output must be absent or empty and must not overlap input;
- raw materialization copies and verifies rather than hard-links;
- empty label files are valid, missing/malformed labels fail;
- CLAHE requires OpenCV and never falls back to another algorithm;
- generated split manifests use relative paths;
- unknown sensor/scene metadata fails audit.

Update resource documentation to require registry `version` and `reproduce_command`, explain that `sha256` is mandatory before formal integration, and require an explicit `YoloDetector.model_version`.

- [ ] **Step 5: Run all documentation tests**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py
```

Expected: all selected tests PASS and local Markdown links remain valid.

- [ ] **Step 6: Commit executable documentation**

```powershell
git add README.md data_pipeline/README.md docs/call_examples.md docs/manifest_schema.md docs/model_integration_guide.md tests/test_collaboration_docs.py
git commit -m "docs: align handoff examples with hardened APIs"
```

### Task 3: Run complete verification and review

**Files:**
- Verify only; do not modify restricted data, `artifacts/`, or generated manifests.

- [ ] **Step 1: Run the complete automated suite**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
```

Expected: exit code 0 with all existing and newly added tests passing.

- [ ] **Step 2: Run explicit schema verification**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py tests/test_serialization_v1.py
```

Expected: exit code 0 and zero failures.

- [ ] **Step 3: Run the CLI smoke matrix**

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_tool_entrypoints.py tests/test_demo_cli.py tests/test_pipeline_v1_cli.py
```

Expected: both module and direct script styles pass for all public tools.

- [ ] **Step 4: Run the real-data audit read-only**

```powershell
& .\.venv\Scripts\python.exe -c "from tools.audit_dataset import audit_dataset; r=audit_dataset('datasets_r1_base_train/datasets_r1_base_train'); print(r.image_count, r.label_count, r.box_count, r.class_count, r.valid, len(r.exact_duplicate_groups), sum(i.fatal for i in r.issues))"
```

Expected exact output:

```text
750 750 2957 4 True 0 0
```

- [ ] **Step 5: Verify source-data hashes were not modified**

Run the canonical/bootstrap hash-validation tests rather than writing a new source manifest:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_data_bootstrap.py tests/test_dataset_split.py -k "hash or canonical or materialize"
```

Expected: exit code 0 and zero failures.

- [ ] **Step 6: Inspect repository hygiene**

```powershell
git diff --check
git status --short
git diff --stat develop...HEAD
```

Expected: no whitespace errors; only planned source, test, configuration, and documentation files appear; no restricted data or generated artifacts appear.

- [ ] **Step 7: Request independent code review**

Dispatch the reviewer with base `c56fc21` and current `HEAD`. Require file/line findings, plan alignment, data-safety checks, contract/schema alignment, and test evidence. Fix every Critical or Important finding and rerun Steps 1-6.

- [ ] **Step 8: Record final verification evidence**

In the handoff response report the exact pytest count, audit tuple, branch, commit range, changed-file summary, and any intentionally stricter compatibility changes. Do not claim completion unless all preceding commands produced the stated results.
