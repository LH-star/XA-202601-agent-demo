# Detailed README and Module Contracts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the root README sufficient for first-time onboarding and make `docs/module_contracts.md` a uniform, executable handoff contract for all six roles.

**Architecture:** Keep a two-layer documentation model. The root README contains the short project path, module handoff matrix, common commands, and links; the module contract document contains exact Python boundaries, inputs, outputs, examples, resource delivery, fallback ownership, current status, and acceptance commands. Machine-readable truth remains in `common/contracts_v1.py`, `common/interfaces.py`, and `schemas/`.

**Tech Stack:** Markdown, Python 3.10+, pytest, pathlib, regex-based documentation consistency tests.

---

## File Map

- Modify: `README.md` - first-time entry, enriched module handoff matrix, resource delivery checklist, and common acceptance commands.
- Modify: `docs/module_contracts.md` - detailed six-role executable contract and truthful implementation status.
- Modify: `tests/test_collaboration_docs.py` - documentation structure, truthfulness, and link regression tests.
- Reference only: `docs/model_integration_guide.md` - canonical model registration and `PipelineComponents` assembly details.
- Reference only: `docs/issue_backlog.md` - sole task status source; do not duplicate task state in the contract.
- Reference only: `common/interfaces.py`, `common/contracts_v1.py`, `schemas/` - contract truth sources.

### Task 1: Add failing documentation contract tests

**Files:**
- Modify: `tests/test_collaboration_docs.py`
- Test: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Add a level-two section extractor**

Add below `DOCUMENTS`:

```python
def _level_two_section(content: str, heading: str) -> str:
    marker = f"## {heading}"
    start = content.find(marker)
    assert start >= 0, f"missing heading: {marker}"
    remainder = content[start + len(marker) :]
    next_heading = remainder.find("\n## ")
    return remainder if next_heading < 0 else remainder[:next_heading]
```

- [ ] **Step 2: Add a failing root README handoff test**

Append:

```python
def test_root_readme_has_executable_module_handoff_and_resource_checklist():
    content = (ROOT / "README.md").read_text(encoding="utf-8")
    required_terms = [
        "## 模块交接速查",
        "上游/调用方",
        "下游/调用对象",
        "主要输入",
        "主要输出",
        "最小验收入口",
        "## 正式模型与资源交付",
        "`model_id`",
        "`sha256`",
        "`dataset_version`",
        "python -m tools.run_pipeline_v1",
    ]
    missing = [term for term in required_terms if term not in content]
    assert not missing, f"README.md missing: {missing}"
```

- [ ] **Step 3: Add a failing per-role module contract test**

Append:

```python
def test_module_contracts_use_uniform_executable_handoffs_for_all_roles():
    content = (ROOT / "docs/module_contracts.md").read_text(encoding="utf-8")
    headings = [
        "5. 同学 1：系统架构与集成",
        "6. 同学 2：数据审计与数据工程",
        "7. 同学 3：场景认知、质量评估与任务决策",
        "8. 同学 4：目标检测与 mAP",
        "9. 同学 5：增量学习",
        "10. 同学 6：部署与性能测试",
    ]
    required_terms = [
        "**代码目录**",
        "### 调用关系",
        "### Protocol / 方法签名",
        "### 输入",
        "### 输出",
        "### 最小调用示例",
        "### 资源交付",
        "### 错误与 fallback",
        "### 当前状态与正式替换",
        "### 验收命令",
    ]

    for heading in headings:
        section = _level_two_section(content, heading)
        missing = [term for term in required_terms if term not in section]
        assert not missing, f"{heading} missing: {missing}"
```

- [ ] **Step 4: Add a failing truthfulness test**

Append:

```python
def test_contract_docs_distinguish_defined_interfaces_from_real_implementations():
    content = (ROOT / "docs/module_contracts.md").read_text(encoding="utf-8")
    required_terms = [
        "GitHub Actions 尚未实现",
        "IncrementalEvaluator",
        "结果 Contract 和公共 Protocol 已定义",
        "正式 Evaluator 尚未实现",
        "没有真实 Ascend 实测",
    ]
    missing = [term for term in required_terms if term not in content]
    assert not missing, f"docs/module_contracts.md missing: {missing}"
    assert "PR3 增加配置、模型注册、CPU backend、CI 与自动门禁" not in content
```

- [ ] **Step 5: Run the focused tests and verify failure**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q `
  tests/test_collaboration_docs.py `
  -k "executable_module_handoff or uniform_executable_handoffs or distinguish_defined_interfaces"
```

Expected: three failing tests reporting missing README/contract headings and truthful status phrases.

- [ ] **Step 6: Commit the failing tests**

```powershell
git add tests/test_collaboration_docs.py
git diff --cached --check
git commit -m "test: require executable documentation handoffs"
```

### Task 2: Enrich the root README without duplicating detailed contracts

**Files:**
- Modify: `README.md`
- Test: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Add a public acceptance entry after local data initialization**

Add `## 公共运行与验收入口` after `## 团队本地数据初始化`. Include these exact commands and explain that angle-bracket values must be replaced:

```powershell
# Public contract and integration baseline
& ".\.venv\Scripts\python.exe" -m pytest -q

# Frozen local data split; replace the source path
& ".\.venv\Scripts\python.exe" -m tools.bootstrap_local_data `
  --source "D:\path\to\datasets_r1_base_train"

# Contracts v1 single-frame reference pipeline; replace the image path
& ".\.venv\Scripts\python.exe" -m tools.run_pipeline_v1 `
  --image "D:\path\to\one_ir_or_sar_image.png"
```

State explicitly that successful reference output proves interface integration only, not scene accuracy, detection mAP, incremental metrics, or Ascend FPS.

- [ ] **Step 2: Replace `## 六人岗位分工` with `## 模块交接速查`**

Use the following columns:

```markdown
| 岗位 | 主目录 | 上游/调用方 | 下游/调用对象 | 主要输入 | 主要输出 | 当前状态 | 最小验收入口 |
```

Populate six rows with these boundaries:

1. Student 1: `common/`, `pipeline/`; upstream CLI/data and role implementations; downstream all online components; input `ImageInput` and registered components; output `PipelineResult`; formal foundation plus reference assembly; tests `tests/test_contracts_v1.py` and `tests/test_pipeline_v1.py`.
2. Student 2: `data_pipeline/`, data tools; upstream restricted source dataset; downstream students 3/4/5; input raw images, YOLO labels, classes; output `base_split_v1`, manifests, Dataset, `dataset.yaml`; formal data foundation; bootstrap command.
3. Student 3: `scene_understanding/`, `decision/`; called by Pipeline; requests detector via Router; input `ImageInput`, `SceneResult`, `QualityResult`; output `SceneResult`, `QualityResult`, `StrategyResult`; reference; module README and contract tests.
4. Student 4: `detection/`; called by Router/Pipeline; feeds Selector and deployment export; input `ImageInput`, `DetectionRequest`; output `DetectionResult`, model resources, ONNX; adapter foundation plus reference detector; `tests/test_yolo_backend.py`.
5. Student 5: `incremental/`; called online by Pipeline and offline by model promotion workflow; consumes detections and model versions; output selection/evaluation results; reference selector and pending evaluator; `tests/test_pipeline_v1.py -k incremental`.
6. Student 6: `deployment/`; consumes registered ONNX/OM and test inputs; feeds timing/benchmark reports to integration; outputs adapted module contracts, `DeploymentTimingResult`, `DeploymentBenchmarkResult`; pending implementation; `tests/test_json_schemas.py -k deployment`.

Keep the existing scoring responsibilities below the table as short prose or link them to `docs/issue_backlog.md`; do not maintain task statuses in two places.

- [ ] **Step 3: Add `## 正式模型与资源交付` after `## 代码写在哪里`**

Add a compact table with these fields:

```markdown
| 字段 | 要求 |
| `model_id` | 稳定、唯一、小写 snake_case |
| `version` | 可追踪版本，不使用 `latest` 代替 |
| `owner` | 对应岗位负责人 |
| `artifact_path` | `artifacts/models/` 下的仓库相对路径 |
| `sha256` | 权重确定后的 64 位小写摘要 |
| `dataset_version` | 必须为冻结的数据/split 版本，如 `base_split_v1` |
| `config_path` | 可提交的训练、推理或导出配置 |
| `metrics_path` | 可提交的 JSON/CSV 指标与评估口径 |
| `reproduce_command` | 可复制的训练、评估或导出命令 |
```

Link to `docs/model_integration_guide.md` and `configs/model_registry.example.yaml`. State that weights, raw data, local `artifacts/`, and `runs/` remain outside Git.

- [ ] **Step 4: Run the root README tests**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py `
  -k "root_readme or executable_module_handoff or valid_local_links"
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit the README change**

```powershell
git add README.md
git diff --cached --check
git commit -m "docs: add executable project handoff overview"
```

### Task 3: Expand `module_contracts.md` into a uniform execution contract

**Files:**
- Modify: `docs/module_contracts.md`
- Test: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Correct the Contracts v1 status section**

Keep PR1 and PR2 history, then replace the unimplemented PR3 claim with:

```text
PR3 规划包括正式模型注册、CPU/设备 backend、CI 和自动门禁。当前模型注册基础已存在；正式 backend 与 GitHub Actions 尚未实现，不得把规划写成完成状态。
```

State that business imports use `common.contracts`, while version definitions and schema tests may use `common.contracts_v1`.

- [ ] **Step 2: Add `## 4. 文档职责与契约真源`**

Add a responsibility table for:

```text
README.md
docs/module_contracts.md
docs/model_integration_guide.md
docs/issue_backlog.md
module README files
common/contracts_v1.py
common/interfaces.py
schemas/*.schema.json
```

State that Markdown explains usage, Python classes define in-process types, Protocols define behavior, and JSON Schema validates serialized boundaries.

- [ ] **Step 3: Replace role sections with the uniform headings**

Use these exact level-two headings:

```markdown
## 5. 同学 1：系统架构与集成
## 6. 同学 2：数据审计与数据工程
## 7. 同学 3：场景认知、质量评估与任务决策
## 8. 同学 4：目标检测与 mAP
## 9. 同学 5：增量学习
## 10. 同学 6：部署与性能测试
```

Each section must contain:

```markdown
**代码目录**
### 模块定位
### 负责
### 不负责
### 调用关系
### Protocol / 方法签名
### 输入
### 输出
### 最小调用示例
### 资源交付
### 错误与 fallback
### 当前状态与正式替换
### 验收命令
```

- [ ] **Step 4: Document exact Student 1 interfaces**

Use the real signatures:

```python
build_pipeline(components: PipelineComponents) -> V1Pipeline
V1Pipeline.run(item: ImageInput, trace_id: str | None = None) -> PipelineResult
DetectorRouter.resolve(detector_id: str) -> Detector
```

Document `PipelineComponents`, requested/resolved detector IDs, fallback ownership, frame/trace identity, safe JSON serialization, and reference component replacement through factory assembly rather than editing `v1_controller.py`.

Acceptance commands:

```powershell
python -m pytest -q tests/test_contracts_v1.py tests/test_pipeline_v1.py tests/test_pipeline_factory.py
python -m tools.run_pipeline_v1 --image "D:\path\to\one_image.png"
```

- [ ] **Step 5: Document exact Student 2 boundaries**

Document:

```python
Preprocessor.process(item: ImageInput, ops: tuple[str, ...]) -> ImageInput
MultiModalManifestDataset(manifest_path, mode, transform=None)
```

Inputs are restricted source data, YOLO labels, classes, and canonical split config. Outputs are audit reports, portable manifests, Dataset samples, and local YOLO datasets. Include the bootstrap CLI and state that metadata identity and label hashes are preserved.

Acceptance commands:

```powershell
python -m pytest -q tests/test_dataset_audit.py tests/test_dataset_split.py tests/test_data_bootstrap.py tests/test_data_engineering_manifests.py
python -m tools.bootstrap_local_data --source "D:\path\to\datasets_r1_base_train"
```

- [ ] **Step 6: Document exact Student 3 interfaces**

Use:

```python
SceneAnalyzer.analyze(item: ImageInput, trace_id: str) -> SceneResult
QualityEstimator.assess(item: ImageInput, trace_id: str) -> QualityResult
DecisionEngine.plan(scene: SceneResult, quality: QualityResult) -> StrategyResult
```

Document allowed scenes/sensors, detector request ownership, ordered preprocessing operations, threshold constraints, unknown-scene behavior, and the current metadata/statistics/rules reference implementations. State that weather, occlusion, and interference are not supervised labels.

Acceptance command:

```powershell
python -m pytest -q tests/test_interfaces.py tests/test_pipeline_v1.py -k "scene or quality or strategy"
```

- [ ] **Step 7: Document exact Student 4 interface**

Use:

```python
Detector.detect(item: ImageInput, request: DetectionRequest) -> DetectionResult
```

Document `detector_id`, original-image `xyxy_pixels`, threshold ownership, class order, empty results, ONNX handoff, and model resource fields. State that `YoloDetector` and postprocessing are adapter foundations, while the bright-region detector is reference and `det_ir`/`det_sar` formal weights remain pending.

Acceptance command:

```powershell
python -m pytest -q tests/test_yolo_backend.py tests/test_pipeline_v1.py -k "detect or rout or fallback"
```

- [ ] **Step 8: Document exact Student 5 interfaces**

Use:

```python
IncrementalSelector.select(item: ImageInput, detections: DetectionResult) -> IncrementalSelectionResult
IncrementalEvaluator.evaluate(base_model_version: str, candidate_model_version: str, stage: str) -> IncrementalEvaluationResult
```

State exactly:

```text
IncrementalEvaluationResult 的结果 Contract 和 IncrementalEvaluator 公共 Protocol 已定义；在线 metadata Selector 是 reference，正式 Evaluator 尚未实现，Replay/KD/EWC、New-mAP 和 KRR 报告尚未交付。
```

Separate online candidate selection from offline training/promotion and document rejection behavior that leaves the stable model unchanged.

Acceptance command:

```powershell
python -m pytest -q tests/test_interfaces.py tests/test_contracts_v1.py tests/test_pipeline_v1.py -k incremental
```

- [ ] **Step 9: Document exact Student 6 boundary**

State that there is no frozen public deployment backend Protocol yet. A concrete ONNX/OM backend remains internal to SceneAnalyzer or Detector adapters and must return existing Contracts. Document `DeploymentTimingResult` versus `DeploymentBenchmarkResult`, ONNX input/output schema, CPU versus Ascend evidence, and this truthful status:

```text
当前只有 Contract、Schema、README 和任务规划，没有真实 Ascend 实测；任何 FPS 或延迟必须标注 backend、设备、warmup 和 measured runs。
```

Acceptance command:

```powershell
python -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py -k deployment
```

- [ ] **Step 10: Add shared call flow, resource delivery, and acceptance matrices**

After role sections add:

```markdown
## 11. 在线与离线调用关系
## 12. 统一错误、warning 与 fallback
## 13. 正式模型与资源交付契约
## 14. 模块验收矩阵
```

The resource table must reuse the fields from `docs/model_integration_guide.md`: `model_id`, `owner`, `module`, `backend`, `artifact_path`, `sha256`, `input_size`, `dataset_version`, `config_path`, `metrics_path`. Link rather than duplicate registry implementation details.

The acceptance matrix must map each student to a module README, public interface, required artifacts, and exact test/CLI entry.

- [ ] **Step 11: Run the focused contract documentation tests**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py `
  -k "module_contracts or uniform_executable_handoffs or distinguish_defined_interfaces or valid_local_links or json_examples"
```

Expected: all selected tests pass and all JSON examples parse.

- [ ] **Step 12: Commit the module contract change**

```powershell
git add docs/module_contracts.md
git diff --cached --check
git commit -m "docs: define executable module handoff contracts"
```

### Task 4: Verify the complete documentation change

**Files:**
- Verify: `README.md`
- Verify: `docs/module_contracts.md`
- Verify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Scan for stale or misleading claims**

Run:

```powershell
rg -n "PR3 增加配置、模型注册、CPU backend、CI 与自动门禁|真实 Ascend 实测已完成|正式 Evaluator 已完成" `
  README.md docs/module_contracts.md
```

Expected: no output.

- [ ] **Step 2: Check all documentation links and examples**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q tests/test_collaboration_docs.py
```

Expected: all documentation tests pass.

- [ ] **Step 3: Run the full test suite**

Run:

```powershell
& "D:\Documents\LH\PyTorch\plan\.venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider
```

Expected: at least the existing 83 tests plus the three new documentation tests pass, with zero failures.

- [ ] **Step 4: Check diff quality and scope**

Run:

```powershell
git diff --check
git status --short
git diff --stat develop...HEAD
```

Expected: no whitespace errors; only the design, plan, README, module contract, and collaboration test files are changed by this task.

- [ ] **Step 5: Commit any final documentation test adjustments**

Only if Task 4 required a correction:

```powershell
git add README.md docs/module_contracts.md tests/test_collaboration_docs.py
git diff --cached --check
git commit -m "test: validate documentation handoff consistency"
```

If no correction was needed, do not create an empty commit.
