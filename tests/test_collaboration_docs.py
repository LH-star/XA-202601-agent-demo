import json
import re
from pathlib import Path

import yaml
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


def test_detection_optimization_v1_operator_contract_is_documented():
    content = (ROOT / "detection" / "README.md").read_text(encoding="utf-8")
    section = _level_two_section(content, "Detection Optimization v1")
    plan = (
        ROOT
        / "docs/superpowers/plans/2026-09-05-detection-performance-optimization.md"
    ).read_text(encoding="utf-8")
    required = [
        "det_ir_raw_e50_candidate",
        "det_ir_raw_e100_candidate",
        "det_sar_raw_e50_candidate",
        "det_sar_denoise_light_e50_candidate",
        "tools.run_detection_optimization plan",
        "tools.run_detection_optimization train",
        "tools.run_detection_optimization compare",
        "selection_split=val",
        "0.005",
        "artifacts/optimization_locks/<candidate_id>.lock",
        "artifacts/experiments/detection_optimization_v1/",
    ]
    missing = [term for term in required if term not in section]
    assert not missing, f"Detection Optimization v1 section missing: {missing}"

    processed_view_command = (
        "python -m tools.build_sensor_yolo_views "
        "--input artifacts/yolo_dataset_denoise_light "
        "--manifest docs/base_split_manifest.csv "
        "--output artifacts/yolo_dataset_denoise_light/views"
    )
    assert processed_view_command in section
    assert "strict child of `artifacts/experiments/detection_optimization_v1/`" in plan
    for boundary in (
        "test 只执行 membership/path/hash 完整性检查",
        "不进入训练、评估或排名",
        "不会提升候选模型",
        "不会评估 test",
        "不会修改 registry",
        "不会修改 Pipeline",
        "不会导出 ONNX/OM",
        "不会更改开发板 release",
        "四个候选产物",
        "两个 baseline 产物",
        "当前冻结正式检测器",
    ):
        assert boundary in section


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
        "prepare_incremental_round",
        "run_demo",
        "evaluate_strategy_ablation",
        "run_decision_v2_experiment",
        "evaluate_decision_v2",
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
        "check_training_environment": (),
        "make_processed_yolo_dataset": ("--input", "--output", "--mode"),
        "prepare_yolo_dataset": ("--source", "--output", "--split-manifest"),
        "prepare_incremental_round": ("--source", "--output"),
        "run_demo": ("--image", "--classes"),
        "evaluate_strategy_ablation": ("--dataset", "--output", "--metrics"),
        "run_decision_v2_experiment": ("--dataset", "--output", "--device", "--dry-run"),
        "evaluate_decision_v2": ("--dataset", "--run-root", "--device"),
        "run_formal_pipeline": ("--image", "--sensor", "--runtime", "--output-json"),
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


def test_backlog_is_the_planning_source_and_github_issues_track_live_execution():
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    collaboration = (ROOT / "docs/team_collaboration.md").read_text(encoding="utf-8")

    assert "任务规划基线" in root
    assert "GitHub Issues" in root
    assert "GitHub Issues 保存实时状态" in backlog
    assert "Closes #<Issue 编号>" in collaboration
    for heading in [
        "### 同学 3：场景认知与决策交付卡",
        "### 同学 4：目标检测交付卡",
        "### 同学 5：增量学习交付卡",
        "### 同学 6：部署与工程化交付卡",
    ]:
        assert heading in backlog

    for term in ["必须实现的接口", "资源与报告", "验收命令", "PR 必交", "同学 1 集成"]:
        assert backlog.count(term) >= 4


def test_backlog_records_the_current_single_developer_critical_path():
    backlog = (ROOT / "docs" / "issue_backlog.md").read_text(encoding="utf-8")

    required_terms = [
        "## 当前单人开发模式",
        "历史六人岗位编号保留",
        "环境与数据门禁",
        "IR/SAR 正式检测基座",
        "scene_v1 正式接入",
        "decision_v1",
        "正式 Pipeline",
        "官方类别增量",
        "310B",
    ]
    missing_terms = [term for term in required_terms if term not in backlog]
    assert not missing_terms, f"docs/issue_backlog.md missing single-developer path: {missing_terms}"


def test_backlog_defines_executable_issue_workflow_and_current_queue():
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    required_terms = [
        "## GitHub Issue 执行规则",
        "W 表示项目里程碑周次",
        "不是成员开始工作的日期",
        "W1-S2-01",
        "W2-S2-01",
        "W1-S4-01",
        "## 当前发布队列",
        "W3-S2-01",
        "W1-S3-01",
        "W2-S4-01",
        "W2-S4-02",
        "W1-S5-01",
        "W1-S6-01",
        "每日执行节奏",
        "每日进度回复",
        "阻塞与错误上报",
        "完整执行命令",
        "完整错误日志",
        "Definition of Done",
        "模型共享位置",
        "SHA256",
        "不得自行修改 canonical split",
    ]
    missing_terms = [term for term in required_terms if term not in backlog]
    assert not missing_terms, f"docs/issue_backlog.md missing: {missing_terms}"


def test_backlog_defines_published_deliverables_effort_and_acceptance_meaning():
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    required_terms = [
        "## 已发布 Issue 逐项交付清单",
        "W2-S3-01",
        "W2-S5-01",
        "W2-S6-01",
        "预计工期",
        "难度",
        "4–7 个工作日",
        "5–7 个工作日",
        "2–3 个工作日",
        "## 验收命令是什么意思",
        "专项 pytest",
        "全量 pytest",
        "训练 smoke",
        "固定 test 评估",
        "manifest/SHA256",
        "ONNX Runtime",
        "ATC",
        "ACL/310B benchmark",
        "不能证明",
        "防 metadata/文件名泄漏测试",
        "从文件名、目录或 metadata 推断 scene",
        "混淆矩阵",
        "Macro-F1",
        "old mAP50 before/after",
        "KRR",
        "New-mAP",
        "deployment/check_onnx.py",
        "PT→ONNX 由模型负责人完成",
        "同学 6 负责 ONNX Runtime、一致性验证、ONNX→OM、ACL 和 310B benchmark",
        "W4-S6-02",
    ]
    missing_terms = [term for term in required_terms if term not in backlog]
    assert not missing_terms, f"docs/issue_backlog.md missing: {missing_terms}"


def test_backlog_lists_all_published_issues_and_synced_handoff_rules():
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")

    required_issue_links = {
        13: "W1-S3-01",
        14: "W1-S5-01",
        15: "W1-S6-01",
        16: "W2-S2-02",
        17: "W2-S4-01",
        18: "W2-S4-02",
        19: "总览",
        21: "W2-S3-01",
        22: "W2-S5-01",
        23: "W2-S6-01",
        33: "W3-S2-01",
        34: "W2-S1-02",
    }
    for issue_number, task_id in required_issue_links.items():
        issue_url = (
            "https://github.com/LH-star/"
            f"XA-202601-agent-demo/issues/{issue_number}"
        )
        assert issue_url in backlog, f"missing GitHub Issue #{issue_number}"
        assert task_id in backlog, f"missing task id for Issue #{issue_number}"

    required_rules = [
        "## 已发布 Issue 逐项交付清单",
        "`artifacts/yolo_dataset/views/ir/dataset.yaml`",
        "`artifacts/yolo_dataset/views/sar/dataset.yaml`",
        "IR：380 / 77 / 83",
        "SAR：160 / 27 / 23",
        "`configs/model_registry.yaml`",
        "`configs/model_registry.example.yaml` 只是字段模板",
        "同学 4 负责 PT→ONNX",
        "同学 6 负责 ONNX Runtime",
        "blocked by #16",
        "不阻塞 raw 检测 baseline",
        "不新增天气、雾、雨、遮挡或干扰监督标签",
        "截图、工作日志、官方示例图或官方原始预训练权重",
        "开放，优先实施",
        "暂缓不等于完成",
        "不记录 PR 复审进度",
    ]
    missing_rules = [term for term in required_rules if term not in backlog]
    assert not missing_rules, f"docs/issue_backlog.md missing synced rules: {missing_rules}"
    assert "等待 PR 复审" not in backlog
    for issue_number in required_issue_links:
        assert backlog.count(f"### [#{issue_number} ") == 1


def test_backlog_splits_sensor_views_from_augmentation_and_keeps_contracts_v1():
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    deployment = (ROOT / "deployment/README.md").read_text(encoding="utf-8")

    required_terms = [
        "W2-S2-02",
        "构建 canonical IR/SAR YOLO 训练视图",
        "只负责解除 #17/#18 的数据入口阻塞",
        "W3-S2-01",
        "生成分模态增强候选并维护排除清单",
        "不阻塞 raw 检测 baseline",
        "Contracts v1 正式组件装配",
        "requested_detector_id",
        "resolved_detector_id",
        "轻量可部署决策策略模型 v1",
        "PT/ONNX/OM 后处理与原图坐标一致性",
        "ONNX Runtime CPU backend、benchmark 与 Pipeline 计时接入",
        "更新 `docs/data_engineering_report.md`",
        "`sensor_type` 只能是 `IR / SAR / UNKNOWN`",
    ]
    missing_terms = [term for term in required_terms if term not in backlog]
    assert not missing_terms, f"docs/issue_backlog.md missing revised plan: {missing_terms}"

    forbidden_terms = [
        "Pipeline v2",
        "Decision Model v1",
        "IR/SAR sensor views、独立增强候选与 excluded 清单",
    ]
    misleading_terms = [term for term in forbidden_terms if term in backlog]
    assert not misleading_terms, (
        f"docs/issue_backlog.md contains obsolete plan terms: {misleading_terms}"
    )
    assert "平均/P95/FPS" in deployment
    assert "P50/P95" not in deployment


def test_backlog_aligns_published_and_future_work_with_competition_requirements():
    backlog = (ROOT / "docs/issue_backlog.md").read_text(encoding="utf-8")
    contracts = (ROOT / "docs/module_contracts.md").read_text(encoding="utf-8")
    incremental = (ROOT / "incremental/README.md").read_text(encoding="utf-8")
    decision = (ROOT / "decision/README.md").read_text(encoding="utf-8")
    deployment = (ROOT / "deployment/README.md").read_text(encoding="utf-8")

    required_terms = [
        "无旧基础样本类别增量",
        "增量阶段不得读取 base 图像或标签",
        "多轮增量",
        "KRR 允许大于 1",
        "轻量可部署决策策略模型 v1",
        "规则策略只作为 fallback",
        "至少三个不同功能模型",
        "场景描述",
        "所有正式模型",
        "2026 年 9 月 15 日",
        "比赛计分口径为 mAP50",
        "mAP50-95 只作为辅助诊断指标",
        "IR 与 SAR 是独立模态数据",
        "不强制多模态融合",
        "重开，先用 toy/正式 ONNX 并行开发",
        "暂缓，GitHub Issue 已关闭",
        "后续 Issue 发布门禁",
        "8 月 7 日",
        "接口、动作空间、配置、adapter、训练入口和测试",
    ]
    missing_terms = [term for term in required_terms if term not in backlog]
    assert not missing_terms, (
        f"docs/issue_backlog.md missing competition alignment: {missing_terms}"
    )

    obsolete_terms = [
        "| Replay baseline |",
        "| Replay + KD |",
        "先实现 Replay，再实现 Replay+KD",
    ]
    present_obsolete_terms = [term for term in obsolete_terms if term in backlog]
    assert not present_obsolete_terms, (
        f"docs/issue_backlog.md keeps obsolete incremental plan: "
        f"{present_obsolete_terms}"
    )
    assert "增量阶段不得读取 base 图像或标签" in contracts
    assert "Replay + KD" not in contracts
    assert "增量阶段只能使用增量数据集" in incremental
    assert "旧基础样本 Replay" in incremental
    assert "至少三个不同功能模型" in decision
    assert "真实的旧类保持阻断" in deployment
    assert "技术可运行不等于模型精度验收通过" in deployment
    assert "当前只允许短程验证" in incremental
    assert "old_class_bernoulli_kl_v1" in incremental
    assert "基础检测 mAP 的 IoU 口径" not in backlog
    assert "最终多模态输入格式" not in backlog


def test_issue_execution_scopes_labels_and_module_dependencies_are_explicit():
    backlog = (ROOT / "docs" / "issue_backlog.md").read_text(encoding="utf-8")
    collaboration = (ROOT / "docs" / "team_collaboration.md").read_text(
        encoding="utf-8"
    )

    for required in [
        "#34 本轮关闭条件",
        "测试替身验证三功能模型门禁",
        "真实权重执行由 `W3-S1-01` 验收",
        "#22 本轮关闭条件",
        "代理类别划分",
        "正式官方增量指标由 `W3-S5-01` 验收",
    ]:
        assert required in backlog

    assert "`blocked` 标签" in collaboration
    assert "#17/#18" in collaboration

    requirements = {
        "scene_understanding/requirements.txt": [
            "-r ../requirements.txt",
            "torch",
            "torchvision",
            "scikit-learn",
        ],
        "detection/requirements.txt": [
            "-r ../requirements.txt",
            "torch",
            "ultralytics",
                "opencv-python>=4.8,<6",
        ],
        "incremental/requirements.txt": [
            "-r ../detection/requirements.txt",
        ],
        "deployment/requirements.txt": [
            "-r ../requirements.txt",
            "onnx",
            "onnxruntime",
        ],
    }
    for name, terms in requirements.items():
        path = ROOT / name
        assert path.is_file(), f"missing module dependency entry: {name}"
        content = path.read_text(encoding="utf-8")
        for term in terms:
            assert term in content, f"{name} missing dependency: {term}"

    detection_requirements = (ROOT / "detection" / "requirements.txt").read_text(
        encoding="utf-8"
    )
    assert "opencv-python-headless" not in detection_requirements

    readme_commands = {
        "scene_understanding/README.md": (
            "python -m pip install -r scene_understanding/requirements.txt"
        ),
        "detection/README.md": (
            "python -m pip install -r detection/requirements.txt"
        ),
        "incremental/README.md": (
            "python -m pip install -r incremental/requirements.txt"
        ),
        "deployment/README.md": (
            "python -m pip install -r deployment/requirements.txt"
        ),
    }
    for name, command in readme_commands.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        assert command in content, f"{name} missing install command"


def test_readmes_describe_training_gate_and_current_model_boundaries():
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    tools = (ROOT / "tools" / "README.md").read_text(encoding="utf-8")

    assert "tools.check_training_environment" in root
    assert "当前只按元数据/文件名解析" not in root
    assert "官方增量测试集" in root
    assert "ONNX Runtime CPU" in root
    assert "check_training_environment" in tools
    assert "--report-only" in tools


def test_incremental_docs_record_official_round_one_boundary():
    incremental = (ROOT / "incremental" / "README.md").read_text(encoding="utf-8")
    schema = (ROOT / "docs" / "manifest_schema.md").read_text(encoding="utf-8")
    revisions = (ROOT / "docs" / "data-revisions.md").read_text(encoding="utf-8")

    for term in [
        "datasets_r2_inc_train",
        "patrol_boat",
        "armored_vehicle",
        "IR 100",
        "SAR 40",
        "不得使用 base",
        "prepare_incremental_round",
    ]:
        assert term in incremental, f"incremental README missing {term}"
    assert "incremental_round_1" in schema
    assert "views/ir/incremental_manifest.csv" in schema
    assert "1006" in revisions


def test_repository_provides_required_github_task_issue_form():
    form_path = ROOT / ".github/ISSUE_TEMPLATE/task.yml"
    config_path = ROOT / ".github/ISSUE_TEMPLATE/config.yml"
    assert form_path.is_file()
    assert config_path.is_file()

    form = form_path.read_text(encoding="utf-8")
    form_data = yaml.safe_load(form)
    assert isinstance(form_data, dict)
    assert isinstance(form_data.get("body"), list)
    done_blocks = [
        block
        for block in form_data["body"]
        if block.get("id") == "definition_of_done"
    ]
    assert len(done_blocks) == 1
    done_options = done_blocks[0]["attributes"]["options"]
    assert all(not option.get("required", False) for option in done_options)
    required_terms = [
        "name:",
        "description:",
        "title:",
        "任务编号",
        "负责人",
        "任务目标",
        "前置依赖",
        "预计工期",
        "难度",
        "允许修改",
        "禁止修改",
        "输入与资源",
        "接口与输出",
        "每日执行计划",
        "交付物",
        "验收命令",
        "每条命令证明什么",
        "每条命令不能证明什么",
        "阻塞与错误",
        "Definition of Done",
        "我已从最新 develop 创建任务分支",
        "我不会提交数据、权重、runs 或 artifacts",
        "PR 目标将设置为 develop",
    ]
    missing_terms = [term for term in required_terms if term not in form]
    assert not missing_terms, f"task issue form missing: {missing_terms}"

    config = config_path.read_text(encoding="utf-8")
    config_data = yaml.safe_load(config)
    assert isinstance(config_data, dict)
    assert "blank_issues_enabled: false" in config
    assert "docs/issue_backlog.md" in config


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


def test_root_readme_links_the_hardened_interface_migration_guides():
    content = (ROOT / "README.md").read_text(encoding="utf-8")
    migration_section = _level_two_section(content, "本轮接口兼容性与迁移")

    required_groups = {
        "Protocol 签名兼容": [
            "Protocol 方法签名保持不变",
            "`SceneAnalyzer.analyze`",
            "`QualityEstimator.assess`",
            "`DecisionEngine.plan`",
            "`Detector.detect`",
            "`IncrementalSelector.select`",
            "签名兼容",
        ],
        "必须修改的调用与配置": [
            "`YoloDetector`",
            "显式",
            "必填",
            "`model_version`",
            "registry",
            "`version`",
            "`reproduce_command`",
        ],
        "资源 ID 与路由 ID": [
            "`det_ir_v1`",
            "`det_ir`",
            "registry 资源 ID",
            "稳定 Router",
            "显式映射",
        ],
        "模块迁移指南链接": [
            "](common/README.md)",
            "](data_pipeline/README.md)",
            "](pipeline/README.md)",
            "](detection/README.md)",
            "](tools/README.md)",
        ],
        "变化范围": [
            "严格验证",
            "错误语义",
            "资源登记",
            "数据/工具发布流程",
        ],
    }
    for group, terms in required_groups.items():
        missing_terms = [term for term in terms if term not in migration_section]
        assert not missing_terms, f"{group} missing: {missing_terms}"

    forbidden_status_claims = [
        "正式场景模型已经完成",
        "det_ir 和 det_sar 已完成正式训练",
        "增量学习已经完成",
        "Ascend 部署已经完成",
    ]
    present_claims = [
        claim for claim in forbidden_status_claims if claim in migration_section
    ]
    assert not present_claims, f"migration section overstates status: {present_claims}"

    forbidden_router_id_patterns = [
        (
            r"`det_ir_v1`\s*(?:是|等于|作为)\s*"
            r"稳定\s*(?:Router|路由)\s*(?:ID|`detector_id`)"
        ),
        (
            r"稳定\s*(?:Router|路由)\s*(?:ID|`detector_id`)\s*"
            r"(?:是|为|：|:)?\s*`det_ir_v1`"
        ),
    ]
    present_claims = [
        pattern
        for pattern in forbidden_router_id_patterns
        if re.search(pattern, migration_section)
    ]
    assert not present_claims, f"migration section confuses IDs: {present_claims}"

    resource_section = _level_two_section(content, "正式模型与资源交付")
    assert "必须与 Router 或注册表使用的 ID 对齐" not in resource_section
    resource_id_terms = [
        "registry 内唯一",
        "lower_snake_case",
        "资源 ID",
        "`det_ir_v1`",
        "稳定 Router `detector_id`",
        "显式映射",
        "`detectors` 字典键",
        "对象的 `detector_id`",
    ]
    missing_terms = [
        term for term in resource_id_terms if term not in resource_section
    ]
    assert not missing_terms, f"resource ID mapping missing: {missing_terms}"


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
        "GitHub Actions 与官方最终评分尚未实现",
        "增量候选已完成真实 Ascend310B4 OM/ACL 技术验收",
        "IncrementalEvaluator",
        "结果 Contract 和公共 Protocol 已定义",
        "正式 Evaluator 尚未实现",
        "真实 Ascend310B4",
    ]

    missing_terms = [term for term in required_terms if term not in content]
    assert not missing_terms, f"docs/module_contracts.md missing: {missing_terms}"
    assert "PR3 增加配置、模型注册、CPU backend、CI 与自动门禁" not in content


def test_issue_34_contract_and_assembly_docs_are_synchronized():
    required = {
        "common/README.md": [
            "calculate_krr",
            "SceneDescriptionResult",
            "KRR 可以大于 1",
            "old_map_before == 0",
        ],
        "pipeline/README.md": [
            "build_scene_description",
            "validate_functional_model_assembly",
            "IR/SAR 两个 Detector",
            "weather=unknown",
            "PipelineResult 保持不变",
        ],
        "docs/module_contracts.md": [
            "SceneDescriptionResult",
            "calculate_krr",
            "validate_functional_model_assembly",
            "KRR 可以大于 1",
            "old_map_before == 0",
            "IR/SAR 两个 Detector",
            "不增加双图",
        ],
        "docs/issue_backlog.md": [
            "SceneDescriptionResult",
            "validate_functional_model_assembly",
            "KRR 大于 1",
            "old_map_before=0",
            "W2-S1-02` | 同学 1 | 对齐比赛评分契约与三模型验收",
            "契约门禁已完成",
        ],
    }

    for name, terms in required.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        missing = [term for term in terms if term not in content]
        assert not missing, f"{name} missing Issue #34 terms: {missing}"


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


def _migration_section(name: str) -> tuple[str, str]:
    content = (ROOT / name).read_text(encoding="utf-8")
    section = _level_two_section(content, "上一版与当前版")
    for label in ["上一版", "当前版", "兼容性", "负责人需要操作"]:
        assert f"**{label}：**" in section, (
            f"{name} section '## 上一版与当前版' missing semantic label: {label}"
        )
    return content, section


def _assert_semantic_groups(
    name: str,
    section: str,
    groups: dict[str, tuple[str, ...]],
) -> None:
    for group, patterns in groups.items():
        missing = [
            pattern
            for pattern in patterns
            if re.search(pattern, section, flags=re.DOTALL) is None
        ]
        assert not missing, (
            f"{name} section '## 上一版与当前版' missing semantic group "
            f"{group!r}: {missing}"
        )


def _assert_section_forbids(name: str, section: str, terms: tuple[str, ...]) -> None:
    misleading = [term for term in terms if term in section]
    assert not misleading, (
        f"{name} section '## 上一版与当前版' contains misleading terms: "
        f"{misleading}"
    )


def test_affected_module_data_readme_explains_interface_migration():
    name = "data_pipeline/README.md"
    content, section = _migration_section(name)
    _assert_semantic_groups(
        name,
        section,
        {
            "strict label behavior": (
                r"空 label.*合法.*零目标",
                r"missing",
                r"malformed",
                r"非法 UTF-8",
                r"非有限",
                r"越界框",
            ),
            "Dataset behavior": (
                r'MultiModalManifestDataset\(mode="detection"\).*共享严格 YOLO parser',
                r'MultiModalManifestDataset\(mode="classification"\).*未知 `scene_label`'
                r".*`InputError`.*不再返回 `target = -1`",
            ),
            "stem validation responsibility": (
                r"audit、bootstrap、prepare.*YOLO 物化",
                r"拒绝.*stem 大小写.*case.*不一致",
                r"Dataset.*manifest.*`label_path`.*不重新.*stem",
            ),
            "paths and publication": (
                r"manifest.*相对于自身目录解析",
                r"`artifacts/data_manifest.csv`.*本地绝对路径审计.*不得提交或共享",
                r"stale extra files",
                r"hardlink",
                r"partial success metadata",
            ),
            "compatibility and owner action": (
                r"构造函数.*返回结构保持不变",
                r"同学 3/4/5.*正式 manifest.*Dataset",
                r"存在但为空的 label",
                r"`InputError`.*数据修复信号",
            ),
        },
    )
    _assert_section_forbids(
        name,
        section,
        ("缺失 label 等同空 label", "未知场景继续返回 target = -1"),
    )
    assert "`complete`" in _level_two_section(content, "当前状态")


def test_affected_module_pipeline_readme_explains_interface_migration():
    name = "pipeline/README.md"
    content, section = _migration_section(name)
    _assert_semantic_groups(
        name,
        section,
        {
            "stable protocols and identity": (
                r"Protocol 方法签名保持不变",
                r"`analyze/assess/plan/detect/select`",
                r"完整 `FrameMeta`.*`item.meta`",
                r"`frame_id`/`trace_id` identity",
            ),
            "warning aggregation": (
                r"Scene、Quality、Strategy、Detection、Incremental、Timing、Pipeline fallback",
                r"首次出现顺序.*聚合去重",
                r"`PipelineResult.warnings`.*`tuple\[str, \.\.\.\]`",
                r"warnings.*唯一",
                r"warnings.*非空.*`snake_case`",
            ),
            "registry validation": (
                r"`version`.*`reproduce_command`",
                r"仓库相对.*POSIX.*跨平台",
                r"只校验元数据.*不加载模型权重",
            ),
            "compatibility and owner action": (
                r"签名兼容.*行为约束更严格",
                r"私有 tensor.*backend 缓冲",
                r"reference 状态.*模型精度.*Ascend",
                r"负责人需要操作.*warnings.*tuple",
            ),
        },
    )
    _assert_section_forbids(
        name,
        section,
        ("只保留部分 `FrameMeta`", "registry 会加载模型权重"),
    )
    assert "`reference_v1`" in _level_two_section(content, "当前状态")


def test_affected_module_detection_readme_explains_interface_migration():
    name = "detection/README.md"
    content, section = _migration_section(name)
    _assert_semantic_groups(
        name,
        section,
        {
            "stable public interface": (
                r"`Detector.detect\(ImageInput, DetectionRequest\)`",
                r"`DetectionResult` 字段保持不变",
            ),
            "constructor and registry": (
                r"`model_version`.*必填关键字参数",
                r"不能从 `best.pt` 或 `model.pt` 推断",
                r"`version`.*`reproduce_command`",
                r"真实路径.*SHA256",
                r"只校验元数据.*不加载模型权重",
                r"`YoloDetector` 构造时",
            ),
            "data behavior": (
                r"空 label.*合法零目标",
                r"missing.*malformed.*非法编码.*越界框.*失败",
                r"不忽略坏行继续训练",
            ),
            "compatibility and owner action": (
                r"Detector Protocol 签名兼容",
                r"`YoloDetector` 构造调用.*registry 配置需要修改",
                r"`partial` 状态不变",
                r"`resource.model_id`.*registry 资源 ID.*不等于.*稳定路由 ID",
                r"resource.artifact_path.*resource.version.*稳定路由 ID `det_ir`",
            ),
            "example boundary": (
                r"示例 registry 仅演示接口",
                r"真实权重存在后才能实际构造",
            ),
        },
    )
    _assert_section_forbids(
        name,
        section,
        ("model_version 可省略", "model_version 可从权重文件名推断"),
    )
    status = _level_two_section(content, "当前状态")
    assert "`formal_local_cpu_validated`" in status
    assert "`OnnxYoloDetector`" in status

    blocks = re.findall(r"```python\s*(.*?)```", section, flags=re.DOTALL)
    constructor_blocks = [
        block
        for block in blocks
        if "YoloDetector" in block and "load_model_registry" in block
    ]
    assert len(constructor_blocks) == 1, (
        f"{name} migration section requires one YoloDetector registry example"
    )
    constructor_block = constructor_blocks[0]
    for term in [
        '"configs/model_registry.example.yaml"',
        'registry.get("det_ir_v1")',
        "resource.artifact_path",
        "model_version=resource.version",
        'detector_id="det_ir"',
    ]:
        assert term in constructor_block, f"{name} constructor example missing: {term}"
    assert "detector_id=resource.model_id" not in constructor_block, (
        f"{name} constructor example must not use registry model_id as routing ID"
    )
    compile(constructor_block, name, "exec")


def test_model_integration_guide_defines_preprocessing_handoff():
    guide = (ROOT / "docs" / "model_integration_guide.md").read_text(encoding="utf-8")
    detection = (ROOT / "detection" / "README.md").read_text(encoding="utf-8")
    deployment = (ROOT / "deployment" / "README.md").read_text(encoding="utf-8")
    export_spec = (ROOT / "deployment" / "export_onnx_spec.md").read_text(
        encoding="utf-8"
    )
    registry = yaml.safe_load(
        (ROOT / "configs" / "model_registry.example.yaml").read_text(
            encoding="utf-8"
        )
    )

    section = _level_two_section(guide, "模型预处理交接规范")
    handoff_blocks = re.findall(r"```yaml\s*(.*?)```", section, flags=re.DOTALL)
    canonical_blocks = re.findall(
        r"```yaml\s*(.*?)```", export_spec, flags=re.DOTALL
    )
    assert len(handoff_blocks) == 1
    assert len(canonical_blocks) == 1
    handoff = yaml.safe_load(handoff_blocks[0])
    canonical = yaml.safe_load(canonical_blocks[0])

    assert set(handoff) == {"input", "preprocess", "postprocess"}
    assert set(handoff["input"]) == set(canonical["input"])
    assert set(handoff["preprocess"]) == set(canonical["preprocess"])
    assert set(handoff["postprocess"]) == set(canonical["postprocess"])

    detection_models = {
        item["model_id"]: item
        for item in registry["models"]
        if item["module"] == "detection"
    }
    documented_size = [
        handoff["input"]["shape"][-1],
        handoff["input"]["shape"][-2],
    ]
    assert documented_size == [640, 640]
    assert {
        tuple(model["input_size"]) for model in detection_models.values()
    } == {tuple(documented_size)}
    assert handoff["preprocess"]["channels"] == 3
    assert isinstance(handoff["preprocess"]["resize"], str)
    assert isinstance(handoff["preprocess"]["padding"], int)
    assert isinstance(handoff["preprocess"]["color_space"], str)
    assert isinstance(handoff["preprocess"]["normalize"], str)
    assert handoff["postprocess"]["nms"] == "host"
    assert "原始帧尺寸" in section
    assert "resize_mode" not in handoff_blocks[0]
    assert "tensor_layout" not in handoff_blocks[0]
    assert "唯一字段模板" in section
    assert "模型预处理交接规范" in detection
    assert "模型预处理交接规范" in deployment


def test_model_handoff_covers_decision_and_no_old_data_incremental_learning():
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    contracts = (ROOT / "docs" / "module_contracts.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "model_integration_guide.md").read_text(
        encoding="utf-8"
    )

    assert "无旧基础样本类别增量" in root_readme
    assert "已登记的场景、决策、检测和增量候选 ONNX/OM" in root_readme
    assert "无旧基础样本类别增量、KD/LwF/EWC" in contracts
    assert "artifacts/models/decision/<model_id>/" in guide
    assert "SceneAnalyzer、DecisionEngine 或 Detector" in guide
    assert "场景、决策、检测模型以及晋级后的增量候选模型" in guide


def test_decision_readme_explains_v2_reward_evidence_boundary():
    """Keep the candidate-only Decision v2 workflow visible to collaborators."""
    decision = (ROOT / "decision" / "README.md").read_text(encoding="utf-8")

    assert "cross_fitted" in decision
    assert "held_out_validation" in decision
    assert "candidate_not_promoted" in decision
    assert "run_decision_v2_experiment" in decision
    assert "--execute" in decision
    assert "--resume-from-predictions" in decision
    assert "detector_predictions.jsonl" in decision
    assert "detector_jobs" in decision
    assert "detector_models" in decision
    assert "不要使用 `--overwrite-artifacts`" in decision
    assert "promotion_review_required" in decision
    assert "CUDA" in decision


def test_gpu_operator_manual_stays_private_and_public_handoff_is_executable():
    """Keep the operator runbook outside Git while preserving public interfaces."""
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    incremental = (ROOT / "incremental" / "README.md").read_text(encoding="utf-8")

    assert not (ROOT / "docs" / "gpu_machine_runbook.md").exists()
    assert "docs/gpu_machine_runbook.md" not in root_readme
    for text in (
        "candidate_round_1.pt",
        "incremental_data.yaml",
        "training_metadata.json",
        "--require-cuda",
        "accelerator.cuda_available",
        "tools.gpu_handoff pack",
        "tools.gpu_handoff verify",
        "不得提交到 Git",
    ):
        assert text in incremental


def test_root_status_and_contract_order_match_official_round_one_runtime():
    """Prevent the onboarding summary from drifting behind merged delivery state."""
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    contracts = (ROOT / "docs" / "module_contracts.md").read_text(encoding="utf-8")

    assert "R2 Round 1 重训候选等待官方评估" in root_readme
    assert "正式增量数据与基础检测器未到位" not in root_readme
    assert "proxy 实现，正式数据阻塞" not in root_readme
    assert "匿名 `UNKNOWN/AUTO` 输入先调用 SensorResolver" in contracts
    assert "显式 `IR`/`SAR` 输入依次调用 SceneAnalyzer" in contracts


def test_docs_record_strategy_ablation_result_and_official_incremental_class_source():
    """Keep the promotion boundary explicit as experiments and data arrive."""
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    decision_readme = (ROOT / "decision" / "README.md").read_text(encoding="utf-8")
    pipeline_readme = (ROOT / "pipeline" / "README.md").read_text(encoding="utf-8")
    backlog = (ROOT / "docs" / "issue_backlog.md").read_text(encoding="utf-8")
    incremental_readme = (ROOT / "incremental" / "README.md").read_text(encoding="utf-8")

    for content in (root_readme, decision_readme, pipeline_readme, backlog):
        assert "strategy_ablation_v1" in content
        assert "rule_decision_v1" in content
        assert "decision_v1" in content
        assert "不在 test 上调参" in content

    assert "classes_path" in incremental_readme
    assert "官方" in incremental_readme


def test_docs_record_gpu_handoff_acceptance_without_premature_promotion():
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    decision_readme = (ROOT / "decision" / "README.md").read_text(encoding="utf-8")
    incremental_readme = (ROOT / "incremental" / "README.md").read_text(
        encoding="utf-8"
    )
    decision_metrics = json.loads(
        (ROOT / "docs" / "metrics" / "decision_v2_gpu_handoff.json").read_text(
            encoding="utf-8"
        )
    )
    incremental_metrics = json.loads(
        (
            ROOT
            / "docs"
            / "metrics"
            / "incremental_round_1_gpu_handoff.json"
        ).read_text(encoding="utf-8")
    )

    assert decision_metrics["status"] == "candidate_not_promoted"
    assert decision_metrics["test_used"] is False
    assert decision_metrics["metrics"]["map50_delta_candidate_minus_rule"] < 0.0
    assert "Decision v2 GPU 候选" in decision_readme
    assert "不晋级" in decision_readme

    assert incremental_metrics["status"] == "awaiting_official_evaluation"
    assert incremental_metrics["official_metrics"]["status"] == "not_measured"
    assert incremental_metrics["official_metrics"]["new_map50"] is None
    assert incremental_metrics["official_metrics"]["krr"] is None
    assert all(
        sensor["model_load"]["class_count"] == 6
        for sensor in incremental_metrics["initial_rejected_sensors"].values()
    )
    assert all(
        sensor["smoke"]["max_det_saturated"] is True
        for sensor in incremental_metrics["initial_rejected_sensors"].values()
    )
    assert {
        sensor["smoke"]["sample_id"]
        for sensor in incremental_metrics["initial_rejected_sensors"].values()
    } == {"ir_r2_inc_forest_000001", "sar_r2_inc_forest_000001"}
    assert all(
        sensor["smoke"]["inference"]["conf_threshold"] == 0.25
        and sensor["smoke"]["inference"]["iou_threshold"] == 0.7
        and sensor["smoke"]["class_counts"]
        and len(sensor["candidate_new_class_biases_by_scale"]) == 3
        for sensor in incremental_metrics["initial_rejected_sensors"].values()
    )
    assert all(
        result["prediction_boxes"] < result["inference"]["max_det"]
        and result["new_class_prediction_boxes"] == 0
        and len(result["new_class_biases_by_scale"]) == 3
        for result in incremental_metrics["controlled_initialization_check"].values()
    )

    retrained = incremental_metrics["retrained_candidate"]
    assert incremental_metrics["schema_version"] == (
        "xa_gpu_handoff_acceptance_v2"
    )
    assert retrained["bundle"]["archive_sha256"] == (
        "cd0d3a6e103665a9172e78251cdb7f6a6d46110b1ce1bc1074bf791809998c1b"
    )
    assert retrained["saturation_gate"]["status"] == "passed"
    assert retrained["saturation_gate"]["images_scanned"] == 140
    assert retrained["promotion"]["promoted"] is False
    assert retrained["promotion"]["registry_mutated"] is False
    assert retrained["promotion"]["pipeline_mutated"] is False
    assert all(
        sensor["model_load"]["class_count"] == 6
        and sensor["same_sample_smoke"]["max_det_saturated"] is False
        and sensor["full_training_set_scan"]["max_det_saturated_images"] == 0
        and sensor["full_training_set_scan"]["prediction_boxes_max"] < 300
        and sensor["training"]["kd_step_count"] > 0
        for sensor in retrained["sensors"].values()
    )
    assert "重训候选已通过饱和门禁" in incremental_readme
    assert "等待官方增量测试集" in incremental_readme
    assert "重训候选已通过 140 张" in root_readme
    assert "等待 IR/SAR GPU 训练" not in root_readme


def _weekly_task_status(backlog: str, task_id: str) -> str:
    prefix = f"| `{task_id}` |"
    matches = [line for line in backlog.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, f"expected one weekly backlog row for {task_id}, got {matches}"
    return matches[0].rstrip("|").split("|")[-1].strip()


def test_incremental_gpu_guide_requires_independent_r2_validation_evidence():
    guide = (ROOT / "docs" / "GPU_INCREMENTAL_SCORE_SPRINT.md").read_text(
        encoding="utf-8"
    )

    assert "stratified_holdout_v1" in guide
    assert "fraction=0.2" in guide
    assert "seed=20260705" in guide
    assert "训练与验证清单必须独立且哈希不同" in guide
    assert "上一轮 5 epoch 回包只证明 PR91 损失路径可运行" in guide
    assert "train/val 仍引用同一份" not in guide


def test_closeout_docs_have_one_readiness_entry_and_no_stale_internal_tasks():
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    backlog = (ROOT / "docs" / "issue_backlog.md").read_text(encoding="utf-8")
    pipeline = (ROOT / "pipeline" / "README.md").read_text(encoding="utf-8")
    scene = (ROOT / "scene_understanding" / "README.md").read_text(encoding="utf-8")
    decision = (ROOT / "decision" / "README.md").read_text(encoding="utf-8")
    incremental = (ROOT / "incremental" / "README.md").read_text(encoding="utf-8")
    deployment = (ROOT / "deployment" / "README.md").read_text(encoding="utf-8")

    assert "-m tools.check_project_readiness" in root
    for blocker_id in ("official_incremental_evaluation", "competition_submission_bundle"):
        assert blocker_id in root
    assert "ascend_310b_validation" not in root

    expected_statuses = {
        "W2-S1-02": "已完成",
        "W2-S2-02": "已完成",
        "W2-S3-01": "已完成",
        "W2-S6-01": "已完成",
        "W3-S1-01": "已完成",
        "W3-S2-01": "已关闭：候选研究已收口，不替换 raw",
        "W3-S3-01": "已完成：候选未晋级，规则策略保留",
        "W3-S3-03": "已完成",
        "W3-S5-01": "实现完成：等待官方增量测试集评估",
        "W4-S2-01": "已完成",
        "W4-S3-01": "技术证据已完成，最终汇编随比赛包",
        "W4-S4-01": "技术证据已完成，最终汇编随比赛包",
        "W4-S6-01": "已完成",
    }
    for task_id, status in expected_statuses.items():
        assert _weekly_task_status(backlog, task_id) == status

    assert "`BasicQualityEstimator` 是当前正式可解释质量实现" in pipeline
    assert "`IncrementalBuffer` 是当前正式在线选择实现" in pipeline
    assert "`build_scene_description` 已完成" in scene
    assert "正式可解释质量实现" in decision
    assert "正式在线 metadata-only 选择实现" in incremental
    assert "`cpu_preflight_complete`" in deployment


def test_deployment_status_documents_record_board_auto_validation_without_promoting_candidates():
    required_terms = {
        "README.md": [
            "Ascend310B4",
            "14.94 FPS",
            "15.14 FPS",
            "9.76 FPS",
            "candidate_auto_pipeline_verified",
        ],
        "deployment/README.md": [
            "Ascend310B4",
            "ascend310b4_acl",
            "基础四模型",
            "增量候选",
            "9.76 FPS",
            "candidate_auto_pipeline_verified",
            "--class-count 6",
            "New-mAP50/KRR",
            "build_incremental_candidate_reference",
            "package_incremental_candidate_deployment",
            "真实 R2",
        ],
        "docs/issue_backlog.md": ["基础四模型", "候选技术验收已完成"],
        "docs/module_contracts.md": ["真实 Ascend310B4", "候选技术验收已完成"],
    }
    for name, terms in required_terms.items():
        content = (ROOT / name).read_text(encoding="utf-8")
        missing = [term for term in terms if term not in content]
        assert not missing, f"{name} missing: {missing}"

    readiness_source = (ROOT / "tools/check_project_readiness.py").read_text(
        encoding="utf-8"
    )
    assert "candidate_auto_pipeline_verified" in readiness_source
    assert "incremental_candidate_om_acl_validation_required" not in readiness_source
    assert "real_cann_atc_acl_and_ascend_310b_environment_required" not in readiness_source


def test_data_engineering_report_records_final_sensor_views_and_round_one_handoff():
    report = (ROOT / "docs" / "data_engineering_report.md").read_text(encoding="utf-8")

    for expected in (
        "IR train/val/test = 380/77/83",
        "SAR train/val/test = 160/27/23",
        "R2 Round 1",
        "IR 100",
        "SAR 40",
        "1006",
        "无 fatal 排除样本",
        "增强候选研究已收口",
    ):
        assert expected in report


def test_docs_define_anonymous_sensor_resolution_boundary() -> None:
    scene = (ROOT / "scene_understanding" / "README.md").read_text(encoding="utf-8")
    deployment = (ROOT / "deployment" / "README.md").read_text(encoding="utf-8")
    contracts = (ROOT / "docs" / "module_contracts.md").read_text(encoding="utf-8")

    assert "sensor_v1" in scene
    assert "不从文件名" in scene
    assert "--sensor AUTO" in deployment
    assert "SensorResolutionResult" in contracts


def test_scene_readme_records_sensor_routing_evaluation_boundary() -> None:
    """Keep the frozen sensor_v1 evidence and evaluation boundary discoverable."""
    scene = (ROOT / "scene_understanding" / "README.md").read_text(encoding="utf-8")

    for term in (
        "evaluate_sensor",
        "metrics_test.json",
        "不重新训练",
        "不替代隐藏测试检测 mAP",
    ):
        assert term in scene, f"scene_understanding/README.md missing: {term}"
