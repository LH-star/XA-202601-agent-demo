# Module README Interface Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Synchronize all README files directly affected by the hardening branch so every teammate can distinguish unchanged Protocol signatures from stricter contracts, required call-site changes, and revised data/tool workflows.

**Architecture:** Treat documentation as an executable compatibility surface. Add focused semantic assertions to `tests/test_collaboration_docs.py`, then create or update one responsibility-aligned README group at a time. Preserve the current module-status claims and document only behavior already implemented and covered by the existing 504-test suite.

**Tech Stack:** Markdown, Python 3.11, pytest, regular expressions, pathlib, Git.

---

## File Map

- Create `common/README.md`: authoritative Contracts v1 and cross-module migration rules.
- Create `tools/README.md`: public CLI, typed error, raw/bootstrap, and processed publication workflows.
- Modify `data_pipeline/README.md`: strict dataset-consumer migration notes.
- Modify `pipeline/README.md`: complete `FrameMeta`, warning aggregation, and registry migration notes.
- Modify `detection/README.md`: explicit `model_version` and formal resource handoff.
- Modify `README.md`: concise migration index linking the affected module documents.
- Modify `tests/test_collaboration_docs.py`: executable documentation acceptance tests.

Do not modify production Python, JSON Schema, `docs/issue_backlog.md`, or the README files for scene, decision, incremental, or deployment modules.

### Task 1: Publish the common Contracts v1 migration README

**Files:**
- Create: `common/README.md`
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Add `common/README.md` to the document/link validation set**

Extend `DOCUMENTS` immediately after `"README.md"`:

```python
DOCUMENTS = [
    "README.md",
    "common/README.md",
    ".github/pull_request_template.md",
    # existing entries remain unchanged
]
```

- [ ] **Step 2: Write the failing common migration test**

Add after `test_module_readmes_define_reference_boundaries_and_use_stable_imports()`:

```python
def test_common_readme_documents_hardened_contract_migration():
    content = (ROOT / "common/README.md").read_text(encoding="utf-8")
    required_groups = [
        ["## 当前状态", "正式基础", "Contracts v1"],
        ["## 上一版与当前版", "Protocol 方法签名保持不变", "行为约束变严格"],
        ["FrameMeta", "完整保持", "Preprocessor"],
        ["bool", "NaN", "Infinity", "NumPy 标量"],
        ["warnings", "tuple", "snake_case", "去重"],
        ["common.serialization", "ndarray", "标准 JSON"],
        ["## 负责人需要操作", "SceneAnalyzer", "Detector", "IncrementalSelector"],
    ]
    missing_groups = [
        group
        for group in required_groups
        if any(term not in content for term in group)
    ]
    assert not missing_groups, f"common/README.md missing semantic groups: {missing_groups}"
```

- [ ] **Step 3: Run the common migration test and verify RED**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k "documents_exist or common_readme"
```

Expected: FAIL because `common/README.md` does not exist.

- [ ] **Step 4: Create `common/README.md`**

Create the file with these sections and statements:

````markdown
# Common：Contracts v1 与跨模块接口

## 当前状态

`common/` 是正式基础，集中定义 Contracts v1、Protocol、领域错误和安全序列化。它不包含任何岗位的私有模型实现。

## 上一版与当前版

Protocol 方法签名保持不变：`Preprocessor.process`、`SceneAnalyzer.analyze`、`QualityEstimator.assess`、`DecisionEngine.plan`、`Detector.detect`、`DetectorRouter.resolve`、`IncrementalSelector.select` 和 `IncrementalEvaluator.evaluate` 无需因本轮硬化重命名。

当前版属于“签名兼容、行为约束变严格”：

- `Preprocessor` 可以替换 `ImageInput.image`，但必须完整保持原有 `FrameMeta`；建议直接复用 `item.meta`。
- 公共数值拒绝 `bool`、`NaN`、`Infinity`、非数值和越界值；合法 NumPy 标量会规范化为 Python `int/float`。
- `warnings` 必须是无重复的 `tuple[str, ...]`，每个 code 使用非空 `snake_case`。
- 公共 Contract 不得携带模型私有 tensor、图像 `ndarray` 或设备原始缓冲区。

## 安全序列化

统一使用 `common.serialization.to_dict()` 或 `dumps_json()`。它们会拒绝非有限浮点数和 `ndarray`，并把 Enum、Path、dataclass 与 NumPy 标量转换为标准 JSON 值。

## 兼容性

- 方法名和结果字段：兼容。
- 非法输入以前可能被隐式转换，现在会抛出 `ContractError`。
- Pipeline 边界只接受 `common.contracts` 对象，不接受模块私有结果。

## 负责人需要操作

- SceneAnalyzer、QualityEstimator、DecisionEngine：继续返回原 Contract，同时检查数值、identity 和 warning code。
- Detector：保持 `detect(ImageInput, DetectionRequest)`，并返回明确的 `model_version`。
- IncrementalSelector：保持在线 `select()`，不要在逐帧 Pipeline 中调用离线训练或 Evaluator。
- Deployment：先把 backend 私有输出适配成公共 Contract，再交给 Pipeline。

## 验收

```powershell
python -m pytest -q tests/test_contracts_v1.py tests/test_json_schemas.py tests/test_serialization_v1.py
```
````

- [ ] **Step 5: Run the common migration tests and verify GREEN**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k "documents_exist or common_readme"
```

Expected: selected tests PASS.

- [ ] **Step 6: Commit the common migration README**

```powershell
git add common/README.md tests/test_collaboration_docs.py
git commit -m "docs: explain hardened common contracts"
```

### Task 2: Publish the public tools migration README

**Files:**
- Create: `tools/README.md`
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Add `tools/README.md` to the document/link validation set**

Add `"tools/README.md"` beside the other module README entries in `DOCUMENTS`.

- [ ] **Step 2: Write the failing tools workflow test**

Add:

```python
def test_tools_readme_documents_public_cli_and_transaction_workflows():
    content = (ROOT / "tools/README.md").read_text(encoding="utf-8")
    for tool in [
        "audit_dataset",
        "bootstrap_local_data",
        "build_incremental_manifest",
        "build_scene_manifest",
        "make_processed_yolo_dataset",
        "prepare_yolo_dataset",
        "run_demo",
        "run_pipeline_v1",
    ]:
        assert tool in content

    required_groups = [
        ["python -m tools.", "python tools/", "两种调用方式"],
        ['"ok": false', "退出码 `2`", "stderr", "无 traceback"],
        ["copy + verify", "禁止 hardlink", "SHA256", "source snapshot"],
        ["split_manifest.json", "split_manifest.csv", "dataset.yaml", "完成标记"],
        ["scene_manifest", "incremental_manifest", "成对事务", "回滚"],
        ["staging", "完整校验", "原子发布", "输出目录"],
    ]
    missing_groups = [
        group
        for group in required_groups
        if any(term not in content for term in group)
    ]
    assert not missing_groups, f"tools/README.md missing semantic groups: {missing_groups}"
```

- [ ] **Step 3: Run the tools migration test and verify RED**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k "documents_exist or tools_readme"
```

Expected: FAIL because `tools/README.md` does not exist.

- [ ] **Step 4: Create `tools/README.md`**

Create these sections:

````markdown
# Tools：公共命令与数据发布流程

## 当前状态

`tools/` 提供数据审计、数据集生成、manifest 生成和 reference Pipeline/Demo 的公共 CLI。命令可用不等于对应正式模型已经训练或部署。

## 两种调用方式

以下八个公共工具同时支持模块式和脚本式调用：

`audit_dataset`、`bootstrap_local_data`、`build_incremental_manifest`、`build_scene_manifest`、`make_processed_yolo_dataset`、`prepare_yolo_dataset`、`run_demo`、`run_pipeline_v1`。

```powershell
python -m tools.audit_dataset --help
python tools/audit_dataset.py --help
```

## 错误接口

数据或配置错误输出一个 stdout JSON，例如：

```json
{"ok": false, "error": "label file does not exist"}
```

退出码为 `2`，stderr 为空且无 traceback。程序错误不会通过捕获任意 `Exception` 被静默吞掉。

## Raw 与 bootstrap

上一版可能使用 hardlink 或直接覆盖文件；当前版采用 `copy + verify`，禁止 hardlink，并核对 SHA256、source snapshot、输出目录 identity 和精确文件集合。

成功元数据按 `split_manifest.json`、`split_manifest.csv`、`dataset.yaml` 发布，`dataset.yaml` 是最后完成标记。最终会复核三份内容和文件 identity；失败时清除全部成功标记。

`bootstrap_local_data` 会先生成并验证 staging 文件，再把 `scene_manifest` 与 `incremental_manifest` 作为成对事务发布；第二份失败时两份一起回滚。

## Processed 数据集

输出目录必须不存在或为空，且不能与输入重叠。工具在 staging 中完成图像处理、标签复制、hash、尺寸、文件集合和 manifest 完整校验，再原子发布；发布失败会恢复旧输出或保留明确的隔离路径供人工处理。

## 负责人需要操作

- 不要把缺失标签当成空标签。
- 不要预先在输出目录放置训练文件。
- 只在 `dataset.yaml`、JSON 和 CSV 均存在且通过校验后消费数据集。
- CLI 自动化应读取 stdout JSON 和退出码 `2`，不要解析 traceback。

## 验收

```powershell
python -m pytest -q tests/test_tool_entrypoints.py tests/test_dataset_split.py tests/test_data_bootstrap.py tests/test_data_engineering_manifests.py
```
````

- [ ] **Step 5: Run the tools migration tests and verify GREEN**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k "documents_exist or tools_readme"
```

Expected: selected tests PASS.

- [ ] **Step 6: Commit the tools migration README**

```powershell
git add tools/README.md tests/test_collaboration_docs.py
git commit -m "docs: explain hardened tool workflows"
```

### Task 3: Add consumer migration notes to data, pipeline, and detection

**Files:**
- Modify: `data_pipeline/README.md`
- Modify: `pipeline/README.md`
- Modify: `detection/README.md`
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Write the failing affected-module migration test**

Add:

```python
def test_affected_module_readmes_explain_previous_and_current_interfaces():
    required = {
        "data_pipeline/README.md": [
            "## 上一版与当前版",
            "空 label 文件仍然合法",
            "missing",
            "malformed",
            "非法 UTF-8",
            "case",
            "target = -1",
            "InputError",
            "MultiModalManifestDataset",
        ],
        "pipeline/README.md": [
            "## 上一版与当前版",
            "Protocol 方法签名保持不变",
            "完整 `FrameMeta`",
            "warnings",
            "首次出现顺序",
            "`version`",
            "`reproduce_command`",
        ],
        "detection/README.md": [
            "## 上一版与当前版",
            "Detector.detect",
            "保持不变",
            "model_version",
            "registry.get",
            "resource.version",
            "空 label",
            "missing",
        ],
    }

    for name, terms in required.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        missing = [term for term in terms if term not in content]
        assert not missing, f"{name} missing migration terms: {missing}"
```

- [ ] **Step 2: Run the affected-module test and verify RED**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k affected_module_readmes
```

Expected: FAIL because the three README files lack the migration sections.

- [ ] **Step 3: Add the data consumer migration section**

Insert after `data_pipeline/README.md` section `## 严格数据行为` and before `## MVP/reference 边界`:

```markdown
## 上一版与当前版

**上一版：**检测 Dataset 可能跳过格式错误的标签行，缺失标签可能被当成空目标；分类 Dataset 对未知 `scene_label` 可能返回 `target = -1`。

**当前版：**

- 空 label 文件仍然合法，表示零目标。
- missing、malformed、非法 UTF-8、非有限数值、越界框和图像/标签 stem 大小写不一致都会失败。
- `MultiModalManifestDataset(mode="detection")` 使用共享严格 YOLO parser。
- `MultiModalManifestDataset(mode="classification")` 遇到未知场景会抛 `InputError`，不再返回 `target = -1`。

**兼容性：**Dataset 构造函数和正常样本返回结构保持不变；依赖容错、跳行或 `-1` 标签的调用方必须修改。

**负责人需要操作：**同学 3/4/5 应先通过正式 manifest 读取数据，不自行解析标签；负样本必须提供存在但为空的 label 文件。
```

- [ ] **Step 4: Add the pipeline migration section**

Insert in `pipeline/README.md` after `## MVP/reference 边界` and its retirement paragraph, before `## 在线顺序`:

```markdown
## 上一版与当前版

**上一版：**Pipeline 只检查预处理前后 `FrameMeta` 的部分字段，最终 warnings 主要记录 Router 或 detector fallback。

**当前版：**

- Protocol 方法签名保持不变。
- `Preprocessor.process()` 必须完整保持 `FrameMeta`；应直接复用 `item.meta`。
- `PipelineResult.warnings` 按 Scene、Quality、Strategy、Detection、Incremental、Timing、Pipeline fallback 的首次出现顺序聚合并去重。
- registry 条目必须提供 `version` 和 `reproduce_command`，并使用跨平台安全的仓库相对路径。

**兼容性：**各模块的 `analyze/assess/plan/detect/select` 签名不变；修改元数据、返回非法 warning 或使用旧 registry 的实现会失败。

**负责人需要操作：**各岗位检查完整 identity、warning tuple 和模型资源字段；不要把私有 tensor 或 backend 缓冲区传入 Pipeline。
```

- [ ] **Step 5: Add the detection migration section and executable constructor**

Insert in `detection/README.md` after its reference-boundary retirement paragraph and before `### 负责人接下来要完成的事项`:

````markdown
## 上一版与当前版

`Detector.detect(ImageInput, DetectionRequest)` 和 `DetectionResult` 字段保持不变。直接调用 `YoloDetector` 的代码需要迁移：

```python
from detection.yolo_backend import YoloDetector
from pipeline.model_registry import load_model_registry

registry = load_model_registry("configs/model_registry.yaml")
resource = registry.get("det_ir_v1")

detector = YoloDetector(
    resource.artifact_path,
    model_version=resource.version,
    detector_id=resource.model_id,
)
```

`model_version` 现在是必填关键字参数，不能从 `best.pt` 或 `model.pt` 推断。registry 还必须提供 `version` 和 `reproduce_command`；正式交付补真实路径、指标与 SHA256。

检测训练读取中，空 label 仍是合法零目标；missing、malformed、非法编码或越界框必须失败。不得通过忽略坏行继续训练。

**兼容性：**Detector Protocol 兼容；`YoloDetector` 构造调用和 registry 配置需要修改。
````

- [ ] **Step 6: Run the affected-module migration test and verify GREEN**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k affected_module_readmes
```

Expected: PASS.

- [ ] **Step 7: Run module-specific documentation and API tests**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py tests/test_contracts_v1.py tests/test_pipeline_v1.py tests/test_yolo_backend.py tests/test_yolo_labels.py
```

Expected: all selected tests PASS.

- [ ] **Step 8: Commit the module migration notes**

```powershell
git add data_pipeline/README.md pipeline/README.md detection/README.md tests/test_collaboration_docs.py
git commit -m "docs: add module interface migration notes"
```

### Task 4: Add the root migration index and cross-document safeguards

**Files:**
- Modify: `README.md`
- Modify: `tests/test_collaboration_docs.py`

- [ ] **Step 1: Write the failing root migration-index test**

Add:

```python
def test_root_readme_links_the_hardened_interface_migration_guides():
    content = (ROOT / "README.md").read_text(encoding="utf-8")
    section = _level_two_section(content, "本轮接口兼容性与迁移")
    required = [
        "Protocol 方法签名保持不变",
        "YoloDetector",
        "model_version",
        "`version`",
        "`reproduce_command`",
        "common/README.md",
        "data_pipeline/README.md",
        "pipeline/README.md",
        "detection/README.md",
        "tools/README.md",
    ]
    missing = [term for term in required if term not in section]
    assert not missing, f"migration index missing: {missing}"

    forbidden_claims = [
        "正式场景模型已经完成",
        "det_ir 和 det_sar 已完成正式训练",
        "增量学习已经完成",
        "Ascend 部署已经完成",
    ]
    present = [term for term in forbidden_claims if term in section]
    assert not present, f"migration index overclaims completion: {present}"
```

- [ ] **Step 2: Run the root migration-index test and verify RED**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k root_readme_links
```

Expected: FAIL with `missing heading: ## 本轮接口兼容性与迁移`.

- [ ] **Step 3: Add the root migration index**

Insert after `## 模块交接速查` and its table, before `## 代码写在哪里`:

```markdown
## 本轮接口兼容性与迁移

本轮硬化没有修改 `SceneAnalyzer.analyze`、`QualityEstimator.assess`、`DecisionEngine.plan`、`Detector.detect`、`IncrementalSelector.select` 等 Protocol 方法签名，也没有增删主要结果字段；变化集中在更严格的验证、错误语义、资源登记和数据发布流程。

必须修改的两个调用点：

1. `YoloDetector` 必须显式传入 `model_version`。
2. registry 条目必须提供 `version` 和 `reproduce_command`；正式模型还要提供真实资源和 SHA256。

详细迁移说明：

- [公共 Contract 与序列化](common/README.md)
- [数据读取与严格标签](data_pipeline/README.md)
- [Pipeline identity、warnings 与 registry](pipeline/README.md)
- [检测器构造与模型版本](detection/README.md)
- [公共 CLI 与事务数据流程](tools/README.md)

这些变化不表示正式场景模型、独立 IR/SAR 检测器、增量学习或 Ascend 部署已经完成；各模块当前状态仍以本 README 和 `docs/issue_backlog.md` 为准。
```

- [ ] **Step 4: Run the root migration-index test and verify GREEN**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py -k root_readme_links
```

Expected: PASS.

- [ ] **Step 5: Run all collaboration documentation tests**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_collaboration_docs.py
```

Expected: all documentation tests PASS and all local links resolve.

- [ ] **Step 6: Commit the root migration index**

```powershell
git add README.md tests/test_collaboration_docs.py
git commit -m "docs: index hardened interface migrations"
```

### Task 5: Complete verification and documentation review

**Files:**
- Verify only unless review finds a factual documentation defect.

- [ ] **Step 1: Run the complete automated suite**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Expected: exit code `0`; the current 504 tests plus the newly added documentation tests all PASS.

- [ ] **Step 2: Run the focused interface/documentation suite**

Run:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q `
  tests/test_collaboration_docs.py `
  tests/test_contracts_v1.py `
  tests/test_json_schemas.py `
  tests/test_serialization_v1.py `
  tests/test_pipeline_v1.py `
  tests/test_yolo_backend.py `
  tests/test_yolo_labels.py `
  tests/test_tool_entrypoints.py
```

Expected: zero failures.

- [ ] **Step 3: Inspect documentation scope and repository hygiene**

Run:

```powershell
git diff --check
git status --short
git diff --stat 0e65e86..HEAD
git diff --name-only 0e65e86..HEAD
```

Expected:

- no whitespace errors;
- only `README.md`, the five affected module/tool README files, and `tests/test_collaboration_docs.py` changed after the design commit;
- no production Python, schema, task-status, model artifact, dataset, or generated manifest changes.

- [ ] **Step 4: Request independent documentation review**

Ask the reviewer to compare the implementation with:

```text
docs/superpowers/specs/2026-07-16-module-readme-interface-migration-design.md
```

The reviewer must verify:

- each statement matches current production behavior;
- unchanged Protocol signatures are not described as breaking;
- `YoloDetector.model_version` and registry requirements are described as required migrations;
- data and CLI failure semantics are accurate;
- module completion statuses are unchanged;
- no formal model, metric, or Ascend completion is implied.

Fix every Critical or Important finding, add or adjust a failing documentation test first, and rerun Steps 1–3.

- [ ] **Step 5: Record final evidence**

The handoff must report:

- README files created and modified;
- exact full-suite test count;
- focused-suite result;
- commit list for the README synchronization;
- a concise teammate migration summary;
- confirmation that no production code or module status changed.
