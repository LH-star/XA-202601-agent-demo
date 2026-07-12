import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    "README.md",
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
