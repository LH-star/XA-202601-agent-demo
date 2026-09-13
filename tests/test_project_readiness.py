from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_PATHS = (
    "common/contracts_v1.py",
    "schemas/pipeline_result.schema.json",
    "docs/base_split_manifest.csv",
    "configs/data_split_v1.yaml",
    "configs/model_registry.yaml",
    "docs/metrics/scene_v1.json",
    "docs/metrics/det_ir_v1.json",
    "docs/metrics/det_sar_v1.json",
    "docs/metrics/decision_v2_gpu_handoff.json",
    "docs/metrics/pipeline_onnx_v1_smoke.json",
    "docs/metrics/deployment_preflight_v1.json",
    "docs/metrics/incremental_round_1_gpu_handoff.json",
    "docs/metrics/ascend_auto_v7.json",
    "tools/package_ascend_release_freeze.py",
)


def _copy_evidence(destination: Path) -> Path:
    for relative in EVIDENCE_PATHS:
        source = REPOSITORY_ROOT / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return destination


def _gate(report: dict[str, object], gate_id: str) -> dict[str, object]:
    gates = report["internal_gates"]
    assert isinstance(gates, list)
    return next(gate for gate in gates if gate["gate_id"] == gate_id)


def test_repository_is_ready_except_for_two_external_blockers_after_board_auto_validation() -> None:
    from tools.check_project_readiness import build_readiness_report

    report = build_readiness_report(REPOSITORY_ROOT)

    assert report["schema_version"] == "xa_project_readiness_v1"
    assert report["status"] == "ready_except_external_blockers"
    assert all(gate["status"] == "passed" for gate in report["internal_gates"])
    assert [item["blocker_id"] for item in report["external_blockers"]] == [
        "official_incremental_evaluation",
        "competition_submission_bundle",
    ]
    assert report["summary"] == {
        "internal_passed": 10,
        "internal_failed": 0,
        "external_blockers": 2,
    }
    assert report["local_prerequisites"] == {"checked": False, "resources": []}


def test_missing_evidence_fails_the_corresponding_internal_gate(tmp_path: Path) -> None:
    from tools.check_project_readiness import build_readiness_report

    repo = _copy_evidence(tmp_path / "repo")
    (repo / "docs/metrics/scene_v1.json").unlink()

    report = build_readiness_report(repo)

    assert report["status"] == "internal_gates_failed"
    assert _gate(report, "scene_v1")["status"] == "failed"
    assert "missing" in str(_gate(report, "scene_v1")["reason"])


@pytest.mark.parametrize("bad_text", ["{", '{"status": NaN}'])
def test_invalid_or_non_finite_json_fails_without_escaping(
    tmp_path: Path,
    bad_text: str,
) -> None:
    from tools.check_project_readiness import build_readiness_report

    repo = _copy_evidence(tmp_path / "repo")
    (repo / "docs/metrics/scene_v1.json").write_text(bad_text, encoding="utf-8")

    report = build_readiness_report(repo)

    assert report["status"] == "internal_gates_failed"
    assert _gate(report, "scene_v1")["status"] == "failed"
    json.dumps(report, allow_nan=False)


def test_incremental_gate_requires_retrained_saturation_pass(tmp_path: Path) -> None:
    from tools.check_project_readiness import build_readiness_report

    repo = _copy_evidence(tmp_path / "repo")
    path = repo / "docs/metrics/incremental_round_1_gpu_handoff.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["retrained_candidate"]["saturation_gate"]["saturated_images"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = build_readiness_report(repo)

    assert report["status"] == "internal_gates_failed"
    gate = _gate(report, "incremental_retrain_gate")
    assert gate["status"] == "failed"
    assert "saturated_images" in str(gate["reason"])


def test_ascend_auto_gate_requires_sensor_semantics_and_both_detector_routes(tmp_path: Path) -> None:
    from tools.check_project_readiness import build_readiness_report

    repo = _copy_evidence(tmp_path / "repo")
    path = repo / "docs/metrics/ascend_auto_v7.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["sensor_v1"]["acl_semantic_parity"]["status"] = "fail"
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = build_readiness_report(repo)

    assert report["status"] == "internal_gates_failed"
    gate = _gate(report, "ascend_auto_v7")
    assert gate["status"] == "failed"
    assert "sensor_v1" in str(gate["reason"])


def test_ascend_auto_gate_requires_release_freeze_packaging_entry_point(tmp_path: Path) -> None:
    from tools.check_project_readiness import build_readiness_report

    repo = _copy_evidence(tmp_path / "repo")
    (repo / "tools" / "package_ascend_release_freeze.py").unlink()

    report = build_readiness_report(repo)

    assert report["status"] == "internal_gates_failed"
    gate = _gate(report, "ascend_auto_v7")
    assert gate["status"] == "failed"
    assert "package_ascend_release_freeze.py" in str(gate["reason"])


def test_structurally_invalid_evidence_fails_only_its_gate(tmp_path: Path) -> None:
    from tools.check_project_readiness import build_readiness_report

    repo = _copy_evidence(tmp_path / "repo")
    path = repo / "docs/metrics/decision_v2_gpu_handoff.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["promotion"] = []
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = build_readiness_report(repo)

    assert report["status"] == "internal_gates_failed"
    gate = _gate(report, "decision_v2_review")
    assert gate["status"] == "failed"
    assert all(
        other["status"] == "passed"
        for other in report["internal_gates"]
        if other["gate_id"] != "decision_v2_review"
    )


def test_local_resources_are_reported_without_changing_project_status(tmp_path: Path) -> None:
    from tools.check_project_readiness import build_readiness_report

    repo = _copy_evidence(tmp_path / "repo")
    artifact_root = tmp_path / "local"
    mismatched = artifact_root / "artifacts/models/scene/scene_v1/model.pth"
    mismatched.parent.mkdir(parents=True)
    mismatched.write_bytes(b"not-the-registered-weight")

    report = build_readiness_report(repo, artifact_root=artifact_root)

    assert report["status"] == "ready_except_external_blockers"
    resources = {
        item["model_id"]: item["status"]
        for item in report["local_prerequisites"]["resources"]
    }
    assert report["local_prerequisites"]["checked"] is True
    assert resources["scene_v1"] == "sha256_mismatch"
    assert resources["det_ir_v1"] == "missing"
    assert resources["det_ir_opt_v1"] == "missing"
    assert resources["det_sar_opt_v1"] == "missing"
    assert set(resources) == {
        "decision_v1",
        "decision_v1_onnx",
        "det_ir_opt_v1",
        "det_ir_opt_v1_onnx",
        "det_ir_v1",
        "det_ir_v1_onnx",
        "det_sar_opt_v1",
        "det_sar_opt_v1_onnx",
        "det_sar_v1",
        "det_sar_v1_onnx",
        "scene_v1",
        "scene_v1_onnx",
    }


def test_cli_writes_strict_json_snapshot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from tools.check_project_readiness import main

    output = tmp_path / "readiness.json"
    exit_code = main(
        [
            "--repo-root",
            str(REPOSITORY_ROOT),
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert json.loads(stdout)["status"] == "ready_except_external_blockers"
    assert json.loads(output.read_text(encoding="utf-8")) == json.loads(stdout)
    assert "NaN" not in stdout


def test_committed_portable_snapshot_matches_current_repository_truth() -> None:
    from tools.check_project_readiness import build_readiness_report

    snapshot_path = REPOSITORY_ROOT / "docs/metrics/project_readiness_v1.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    assert snapshot == build_readiness_report(REPOSITORY_ROOT)
