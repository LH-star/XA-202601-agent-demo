import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    "README.md",
    "docs/team_collaboration.md",
    "docs/module_contracts.md",
    "docs/issue_backlog.md",
    "data_pipeline/README.md",
    "scene_understanding/README.md",
    "decision/README.md",
    "detection/README.md",
    "incremental/README.md",
    "deployment/README.md",
    "pipeline/README.md",
]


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
        "README.md": ["git switch develop", "团队协作入口"],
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
