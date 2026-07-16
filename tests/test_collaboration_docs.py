import json
import re
from pathlib import Path

from PIL import Image

from common.contracts import PipelineResult


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    "README.md",
    "common/README.md",
    "tools/README.md",
    ".github/pull_request_template.md",
    "docs/team_collaboration.md",
    "docs/module_contracts.md",
    "docs/model_integration_guide.md",
    "docs/issue_backlog.md",
    "data_pipeline/README.md",
    "scene_understanding/README.md",
    "decision/README.md",
    "detection/README.md",
    "incremental/README.md",
    "deployment/README.md",
    "pipeline/README.md",
]


def _heading_lines(lines: list[str], level: int) -> list[tuple[int, str]]:
    marker = f"{'#' * level} "
    headings = []
    fence_character = None
    fence_length = 0
    for index, line in enumerate(lines):
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence_match:
            delimiter = fence_match.group(1)
            if fence_character is None:
                fence_character = delimiter[0]
                fence_length = len(delimiter)
            elif delimiter[0] == fence_character and len(delimiter) >= fence_length:
                fence_character = None
                fence_length = 0
            continue
        if fence_character is None and line.startswith(marker):
            headings.append((index, line[len(marker) :]))
    return headings


def _level_two_section(content: str, heading: str) -> str:
    marker = f"## {heading}"
    lines = content.splitlines()
    headings = _heading_lines(lines, level=2)
    matches = [index for index, name in headings if name == heading]
    assert matches, f"missing heading: {marker}"
    assert len(matches) == 1, (
        f"duplicate heading: {marker} at lines {[index + 1 for index in matches]}"
    )
    start = matches[0]
    end = next((index for index, _ in headings if index > start), len(lines))
    return "\n".join(lines[start + 1 : end])


def test_collaboration_documents_exist_and_have_valid_local_links():
    missing_files = [name for name in DOCUMENTS if not (ROOT / name).is_file()]
    assert not missing_files

    broken_links = []
    for name in DOCUMENTS:
        path = ROOT / name
        content = path.read_text(encoding="utf-8")
        for raw_link in re.findall(r"\[[^\]]+\]\(([^)]+)\)", content):
            link = raw_link.strip().strip("<>")
            if not link or link.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target = link.split("#", 1)[0]
            if target and not (path.parent / target).resolve().exists():
                broken_links.append((name, raw_link))

    assert not broken_links


def test_documented_json_examples_are_parseable():
    parsed_blocks = 0
    for name in DOCUMENTS:
        content = (ROOT / name).read_text(encoding="utf-8")
        for block in re.findall(r"```json\s*(.*?)```", content, flags=re.DOTALL):
            json.loads(block)
            parsed_blocks += 1

    assert parsed_blocks >= 8


def test_collaboration_rules_cover_branches_roles_and_weeks():
    required_terms = {
        "README.md": [
            "成员从本地开发到 GitHub 合并",
            "git switch develop",
            "git push -u origin HEAD",
            "base: develop",
        ],
        "docs/team_collaboration.md": ["master", "develop", "Pull Request", "短生命周期"],
        "docs/module_contracts.md": [
            "系统架构与集成",
            "数据审计与数据工程",
            "场景认知、质量评估与任务决策",
            "目标检测与 mAP",
            "增量学习",
            "部署与性能测试",
            "JSON",
        ],
        "docs/issue_backlog.md": ["第 1 周", "第 2 周", "第 3 周", "第 4 周"],
    }

    for name, terms in required_terms.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        missing_terms = [term for term in terms if term not in content]
        assert not missing_terms, f"{name} missing: {missing_terms}"


def test_root_readme_describes_actual_pipeline_and_copyable_upload_example():
    content = (ROOT / "README.md").read_text(encoding="utf-8")
    required_terms = [
        "在线与离线双链路",
        "在线不等于联网",
        "模块作用与当前状态",
        "岗位阅读入口",
        "第一次操作步骤",
        "离线数据工程链路",
        "在线推理链路",
        "Preprocessor",
        "SceneAnalyzer",
        "QualityEstimator",
        "DecisionEngine",
        "DetectorRouter",
        "Detector",
        "IncrementalSelector",
        "基础与测试依赖",
        "可直接复制的完整示例",
    ]

    missing_terms = [term for term in required_terms if term not in content]
    assert not missing_terms, f"README.md missing: {missing_terms}"
    assert "xa-202601-current-architecture.png" not in content
    assert "xa-202601-two-layer-architecture.png" not in content


def test_module_contracts_document_the_v1_transition_and_routing_fields():
    content = (ROOT / "docs/module_contracts.md").read_text(encoding="utf-8")
    required_terms = [
        "contract_version",
        "trace_id",
        "DetectionRequest",
        "requested_detector_id",
        "resolved_detector_id",
        "IncrementalSelectionResult",
        "DeploymentBenchmarkResult",
        "common/contracts_v1.py",
    ]

    missing_terms = [term for term in required_terms if term not in content]
    assert not missing_terms, f"docs/module_contracts.md missing: {missing_terms}"


def test_model_integration_guide_defines_code_artifacts_and_registration():
    content = (ROOT / "docs/model_integration_guide.md").read_text(encoding="utf-8")
    required_terms = [
        "PipelineComponents",
        "common.interfaces",
        "common.contracts",
        "artifacts/models",
        "configs/model_registry",
        "SceneAnalyzer",
        "Detector",
        "IncrementalSelector",
        "DeploymentBenchmarkResult",
    ]

    missing_terms = [term for term in required_terms if term not in content]
    assert not missing_terms, f"docs/model_integration_guide.md missing: {missing_terms}"


def test_module_readmes_define_reference_boundaries_and_use_stable_imports():
    module_readmes = [
        "data_pipeline/README.md",
        "scene_understanding/README.md",
        "decision/README.md",
        "detection/README.md",
        "incremental/README.md",
        "deployment/README.md",
        "pipeline/README.md",
    ]

    for name in module_readmes:
        content = (ROOT / name).read_text(encoding="utf-8")
        assert "## MVP/reference 边界" in content, f"{name} missing reference boundary"
        assert "退役条件" in content, f"{name} missing retirement criteria"
        assert "from common.contracts_v1 import" not in content, f"{name} uses versioned business import"


def test_common_readme_documents_hardened_contract_migration():
    content = (ROOT / "common/README.md").read_text(encoding="utf-8")
    required_terms_by_section = {
        "当前状态": ["正式基础", "Contracts v1"],
        "上一版与当前版": [
            "Protocol 方法签名保持不变",
            "行为约束变严格",
            "Preprocessor.process",
            "SceneAnalyzer.analyze",
            "QualityEstimator.assess",
            "DecisionEngine.plan",
            "Detector.detect",
            "DetectorRouter.resolve",
            "IncrementalSelector.select",
            "IncrementalEvaluator.evaluate",
        ],
        "输入、数值与警告迁移规则": [
            "FrameMeta",
            "完整保留",
            "Preprocessor",
            "bool",
            "NaN",
            "Infinity",
            "NumPy 标量",
            "warnings",
            "tuple",
            "snake_case",
            "去重",
        ],
        "安全序列化": ["common.serialization", "ndarray", "标准 JSON"],
        "负责人需要操作": [
            "SceneAnalyzer",
            "QualityEstimator",
            "DecisionEngine",
            "Detector",
            "IncrementalSelector",
            "Deployment",
        ],
    }

    sections = {
        heading: _level_two_section(content, heading)
        for heading in required_terms_by_section
    }
    for heading, terms in required_terms_by_section.items():
        missing_terms = [term for term in terms if term not in sections[heading]]
        assert not missing_terms, (
            f"common/README.md section '## {heading}' missing: {missing_terms}"
        )

    forbidden_terms_by_section = {
        "上一版与当前版": ["Protocol 方法签名不保持不变"],
        "输入、数值与警告迁移规则": [
            "warnings 不需要去重",
            "FrameMeta 无需完整保留",
        ],
    }
    for heading, terms in forbidden_terms_by_section.items():
        misleading_terms = [term for term in terms if term in sections[heading]]
        assert not misleading_terms, (
            f"common/README.md section '## {heading}' contains misleading terms: "
            f"{misleading_terms}"
        )


def test_tools_readme_documents_public_cli_and_transaction_workflows():
    content = (ROOT / "tools/README.md").read_text(encoding="utf-8")
    required_terms_by_section = {
        "当前状态": [
            "数据审计",
            "数据集生成",
            "manifest",
            "reference Pipeline",
            "Demo",
            "不等于正式模型已训练或部署",
        ],
        "两种调用方式": [
            "audit_dataset",
            "bootstrap_local_data",
            "build_incremental_manifest",
            "build_scene_manifest",
            "make_processed_yolo_dataset",
            "prepare_yolo_dataset",
            "run_demo",
            "run_pipeline_v1",
            "python -m tools.",
            "python tools/",
            "两种调用方式",
        ],
        "错误接口": [
            '"ok": false',
            "退出码 2",
            "stdout JSON",
            "stderr",
            "无 traceback",
            "任意 Exception",
        ],
        "Raw 与 bootstrap": [
            "copy + verify",
            "禁止 hardlink",
            "SHA256",
            "source snapshot",
            "精确文件集合",
            "目录 identity",
            "split_manifest.json",
            "split_manifest.csv",
            "dataset.yaml",
            "最后完成标记",
            "scene_manifest",
            "incremental_manifest",
            "成对事务",
            "回滚",
            "正常回滚成功",
            "不留下混合代次",
            "回滚失败",
            "备份",
            "恢复线索",
            "均不得消费",
            "人工核对",
        ],
        "Processed 数据集": [
            "不存在或为空",
            "不与输入重叠",
            "staging",
            "图像处理",
            "标签复制",
            "hash",
            "尺寸",
            "文件集合",
            "完整校验",
            "原子发布",
            "回滚",
            "隔离路径",
        ],
        "负责人需要操作": [
            "缺失 label 是错误",
            "空 label 是合法零目标",
            "不要预放训练文件",
            "dataset.yaml",
            "split_manifest.json",
            "split_manifest.csv",
            "三份元数据",
            "stdout JSON",
            "code 2",
        ],
        "验收": [
            "tests/test_tool_entrypoints.py",
            "tests/test_dataset_split.py",
            "tests/test_data_bootstrap.py",
            "tests/test_data_engineering_manifests.py",
        ],
    }

    sections = {
        heading: _level_two_section(content, heading)
        for heading in required_terms_by_section
    }
    for heading, terms in required_terms_by_section.items():
        missing_terms = [term for term in terms if term not in sections[heading]]
        assert not missing_terms, (
            f"tools/README.md section '## {heading}' missing: {missing_terms}"
        )

    expected_tool_parameters = {
        "audit_dataset": ("--manifest", "--report"),
        "bootstrap_local_data": ("--source",),
        "build_incremental_manifest": ("--input", "--output"),
        "build_scene_manifest": ("--input", "--output", "--process-version"),
        "make_processed_yolo_dataset": ("--input", "--output", "--mode"),
        "prepare_yolo_dataset": ("--source", "--output", "--split-manifest"),
        "run_demo": ("--image", "--classes"),
        "run_pipeline_v1": ("--image", "--output-json"),
    }
    table_rows = []
    for line_number, line in enumerate(
        sections["两种调用方式"].splitlines(),
        start=1,
    ):
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        assert len(cells) == 3, (
            "tools/README.md section '## 两种调用方式' table row "
            f"{line_number} must have exactly 3 cells: {line}"
        )
        table_rows.append((line_number, cells))

    for tool, parameters in expected_tool_parameters.items():
        matching_rows = [
            (line_number, cells)
            for line_number, cells in table_rows
            if cells[0] == f"`{tool}`"
        ]
        assert len(matching_rows) == 1, (
            "tools/README.md section '## 两种调用方式' requires exactly one "
            f"table row for {tool}; found {len(matching_rows)} at lines "
            f"{[line_number for line_number, _ in matching_rows]}"
        )
        line_number, cells = matching_rows[0]
        module_cell, script_cell = cells[1:]
        assert module_cell.startswith(f"`python -m tools.{tool}"), (
            f"tools/README.md table row {line_number} module command for {tool} "
            f"must start with `python -m tools.{tool}`: {module_cell}"
        )
        assert script_cell.startswith(f"`python tools/{tool}.py"), (
            f"tools/README.md table row {line_number} script command for {tool} "
            f"must start with `python tools/{tool}.py`: {script_cell}"
        )
        for parameter in parameters:
            assert parameter in module_cell, (
                f"tools/README.md table row {line_number} module command for {tool} "
                f"missing parameter {parameter}: {module_cell}"
            )
            assert parameter in script_cell, (
                f"tools/README.md table row {line_number} script command for {tool} "
                f"missing parameter {parameter}: {script_cell}"
            )

    forbidden_terms_by_section = {
        "错误接口": ["错误写入 stderr traceback"],
        "Raw 与 bootstrap": [
            "允许 hardlink",
            "第二份发布或已发布结果验证失败时，两份都回滚到原版本，"
            "不能留下混合代次",
        ],
        "Processed 数据集": ["非空输出目录会被直接覆盖"],
    }
    for heading, terms in forbidden_terms_by_section.items():
        misleading_terms = [term for term in terms if term in sections[heading]]
        assert not misleading_terms, (
            f"tools/README.md section '## {heading}' contains misleading terms: "
            f"{misleading_terms}"
        )


def test_backlog_is_the_single_task_source_and_defines_member_acceptance_cards():
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")

    assert "唯一任务领取与进度登记入口" in root
    for heading in [
        "### 同学 3：场景认知与决策交付卡",
        "### 同学 4：目标检测交付卡",
        "### 同学 5：增量学习交付卡",
        "### 同学 6：部署与工程化交付卡",
    ]:
        assert heading in backlog

    for term in ["必须实现的接口", "资源与报告", "验收命令", "PR 必交", "同学 1 集成"]:
        assert backlog.count(term) >= 4


def test_member_readmes_link_to_backlog_cards_and_statuses_are_current():
    links = {
        "scene_understanding/README.md": "../docs/issue_backlog.md#同学-3场景认知与决策交付卡",
        "decision/README.md": "../docs/issue_backlog.md#同学-3场景认知与决策交付卡",
        "detection/README.md": "../docs/issue_backlog.md#同学-4目标检测交付卡",
        "incremental/README.md": "../docs/issue_backlog.md#同学-5增量学习交付卡",
        "deployment/README.md": "../docs/issue_backlog.md#同学-6部署与工程化交付卡",
    }

    for name, link in links.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        assert link in content, f"{name} missing task-card link"

    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    assert "`W1-S1-01`" in backlog and "Contracts v1 已完成" in backlog
    assert "`W2-S1-01`" in backlog and "CPU V1 reference Pipeline 已完成" in backlog


def test_data_docs_define_canonical_bootstrap_and_restricted_asset_boundary():
    required = {
        "README.md": [
            "tools.bootstrap_local_data",
            "base_split_v1",
            "普通成员不得自行选择 seed",
            "Git pull 不会分发受限图片",
        ],
        "data_pipeline/README.md": [
            "tools.bootstrap_local_data",
            "docs/base_split_manifest.csv",
            "base_split_v1",
        ],
        "docs/data_engineering_handoff.md": [
            "tools.bootstrap_local_data",
            "540/104/106",
            "SHA256",
        ],
        "docs/manifest_schema.md": [
            "base_split_manifest.csv",
            "相对于 manifest 文件所在目录",
        ],
        "docs/call_examples.md": ["tools.bootstrap_local_data"],
        "docs/issue_backlog.md": ["base_split_v1", "canonical split"],
    }

    for name, terms in required.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        missing = [term for term in terms if term not in content]
        assert not missing, f"{name} missing: {missing}"


def test_root_readme_has_executable_module_handoff_and_resource_checklist():
    content = (ROOT / "README.md").read_text(encoding="utf-8")
    handoff_section = _level_two_section(content, "模块交接速查")
    handoff_terms = [
        "上游/调用方",
        "下游/调用对象",
        "主要输入",
        "主要输出",
        "最小验收入口",
    ]
    missing_terms = [term for term in handoff_terms if term not in handoff_section]
    assert not missing_terms, f"模块交接速查 missing: {missing_terms}"

    resource_section = _level_two_section(content, "正式模型与资源交付")
    resource_terms = [
        "`model_id`",
        "`sha256`",
        "`dataset_version`",
    ]
    missing_terms = [term for term in resource_terms if term not in resource_section]
    assert not missing_terms, f"正式模型与资源交付 missing: {missing_terms}"

    run_section = _level_two_section(content, "公共运行与验收入口")
    assert "python -m tools.run_pipeline_v1" in run_section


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
    required_headings = [
        "调用关系",
        "Protocol / 方法签名",
        "输入",
        "输出",
        "最小调用示例",
        "资源交付",
        "错误与 fallback",
        "当前状态与正式替换",
        "验收命令",
    ]

    for heading in headings:
        section = _level_two_section(content, heading)
        assert "**代码目录**" in section, f"{heading} missing: **代码目录**"
        subsection_headings = _heading_lines(section.splitlines(), level=3)
        for required_heading in required_headings:
            matches = [
                index for index, name in subsection_headings if name == required_heading
            ]
            assert len(matches) == 1, (
                f"{heading} requires exactly one ### {required_heading}; "
                f"found {len(matches)} at lines {[index + 1 for index in matches]}"
            )


def test_contract_docs_distinguish_defined_interfaces_from_real_implementations():
    content = (ROOT / "docs/module_contracts.md").read_text(encoding="utf-8")
    required_terms = [
        "GitHub Actions 尚未实现",
        "IncrementalEvaluator",
        "结果 Contract 和公共 Protocol 已定义",
        "正式 Evaluator 尚未实现",
        "没有真实 Ascend 实测",
    ]

    missing_terms = [term for term in required_terms if term not in content]
    assert not missing_terms, f"docs/module_contracts.md missing: {missing_terms}"
    assert "PR3 增加配置、模型注册、CPU backend、CI 与自动门禁" not in content


def test_call_examples_execute_real_v1_pipeline_api(tmp_path: Path, capsys):
    content = (ROOT / "docs/call_examples.md").read_text(encoding="utf-8")
    required = [
        "load_v1_image_input",
        "build_v1_demo_pipeline",
        ".run(item",
        "PipelineResult",
        "参考基线",
    ]
    forbidden = [
        "scene_model.predict",
        "decision_model.select_strategy",
        "detector.predict",
    ]

    missing = [term for term in required if term not in content]
    present_forbidden = [term for term in forbidden if term in content]
    assert not missing, f"docs/call_examples.md missing: {missing}"
    assert not present_forbidden, f"docs/call_examples.md obsolete APIs: {present_forbidden}"

    matching_blocks = [
        block
        for block in re.findall(r"```python\s*(.*?)```", content, flags=re.DOTALL)
        if "build_v1_demo_pipeline" in block
    ]
    assert len(matching_blocks) == 1
    block = matching_blocks[0]
    image_call = re.search(r"load_v1_image_input\((?P<argument>[^\n]+)\)", block)
    assert image_call is not None

    image_path = tmp_path / "ir_r1_base_air_000001.png"
    Image.new("L", (32, 32), color=0).save(image_path)
    executable = (
        block[: image_call.start("argument")]
        + repr(str(image_path))
        + block[image_call.end("argument") :]
    )
    namespace: dict[str, object] = {}
    exec(compile(executable, "docs/call_examples.md", "exec"), namespace)

    result = namespace["result"]
    assert isinstance(result, PipelineResult)
    assert result.trace_id == "local-example"
    assert result.scene.scene_label.value == "air"
    assert result.requested_detector_id == "det_ir"
    assert result.resolved_detector_id == "det_ir"
    assert result.detections.boxes == ()

    output = capsys.readouterr().out.splitlines()
    assert output[:3] == ["air", "det_ir det_ir", "()"]
    assert len(output) == 4
    assert "reference_detector" in output[3]


def test_data_docs_describe_hardened_materialization_and_validation_rules():
    required = {
        "data_pipeline/README.md": [
            "不存在或为空",
            "不得与输入目录重叠",
            "copy + verify",
            "禁止 hardlink",
            "空 label 文件合法",
            "missing / malformed label",
            "CLAHE 必须安装 OpenCV",
            "无静默 fallback",
            "相对路径",
            "unknown sensor/scene",
            "fatal",
        ],
        "docs/manifest_schema.md": [
            "空 label 文件合法",
            "missing / malformed label",
            "unknown sensor/scene",
            "fatal",
        ],
        "docs/call_examples.md": [
            "输出目录必须不存在或为空",
            "不得与源数据集重叠",
        ],
    }

    for name, terms in required.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        missing = [term for term in terms if term not in content]
        assert not missing, f"{name} missing hardened rules: {missing}"

    manifest_docs = [
        "data_pipeline/README.md",
        "docs/manifest_schema.md",
        "docs/call_examples.md",
    ]
    portable_terms = [
        "base_split_manifest.csv",
        "split_manifest.csv",
        "scene_manifest.csv",
        "incremental_split_manifest.csv",
        "相对路径",
    ]
    local_audit_terms = [
        "`artifacts/data_manifest.csv`",
        "本地只读审计产物",
        "受限原始数据绝对路径",
        "不得提交或共享",
        "不属于可移植下游 manifest",
    ]
    overbroad_claims = [
        "生成的 manifest 使用相对路径",
        "生成的 manifest 必须写相对路径",
        "所有 manifest 使用相对路径",
    ]

    for name in manifest_docs:
        content = (ROOT / name).read_text(encoding="utf-8")
        missing = [
            term for term in [*portable_terms, *local_audit_terms] if term not in content
        ]
        broad = [term for term in overbroad_claims if term in content]
        assert not missing, f"{name} missing manifest scope rules: {missing}"
        assert not broad, f"{name} overgeneralizes manifest paths: {broad}"


def test_resource_docs_distinguish_draft_templates_from_formal_model_handoffs():
    for name in ["README.md", "docs/model_integration_guide.md"]:
        content = (ROOT / name).read_text(encoding="utf-8")
        required = [
            "`version`",
            "`reproduce_command`",
            "显式 `model_version`",
            "草案模板",
            "草案阶段",
            "真实可访问路径",
            "模型专用复现命令",
            "`sha256`",
        ]
        missing = [term for term in required if term not in content]
        assert not missing, f"{name} missing model handoff rules: {missing}"
