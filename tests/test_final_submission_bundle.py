from __future__ import annotations

import json
import hashlib
import subprocess
import zipfile
from pathlib import Path

import pytest

from tools.build_submission_bundle import (
    BundleError,
    build_final_bundle,
    main,
    validate_final_bundle,
)


RESULT_KEYS = (
    "base_model_base_test",
    "incremental_model_base_test",
    "incremental_model_incremental_test",
)
OM_KEYS = (
    "sensor_v1",
    "scene_v1",
    "decision_v1",
    "det_ir_base",
    "det_sar_base",
    "det_ir_incremental",
    "det_sar_incremental",
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8", newline="\n")


@pytest.fixture
def final_inputs(tmp_path: Path) -> dict[str, Path]:
    repo_root = tmp_path / "repo"
    input_root = tmp_path / "inputs"
    output_dir = tmp_path / "output"
    repo_root.mkdir()
    _write(repo_root / "README.md", "# source\n")
    _write(repo_root / "tools" / "run.py", "print('ok')\n")
    subprocess.run(["git", "init"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.invalid"], cwd=repo_root, check=True)
    subprocess.run(["git", "config", "user.name", "Bundle Fixture"], cwd=repo_root, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_root, check=True)
    subprocess.run(["git", "commit", "-m", "fixture"], cwd=repo_root, check=True, capture_output=True)

    materials = {
        "registration_form": input_root / "materials" / "registration.docx",
        "overall_design_report": input_root / "materials" / "report.docx",
        "technical_presentation": input_root / "materials" / "presentation.pptx",
        "execution_guide": input_root / "materials" / "runbook.md",
        "demo_video": input_root / "materials" / "demo.mp4",
        "dataset_description": input_root / "materials" / "dataset.md",
    }
    for key, path in materials.items():
        _write(path, f"{key}\n".encode("utf-8"))

    fps_evidence = {
        "benchmark_report": input_root / "fps" / "benchmark.json",
        "run_log": input_root / "fps" / "run.txt",
        "monitor_log": input_root / "fps" / "monitor.txt",
        "board_info": input_root / "fps" / "board.txt",
    }
    _write(
        fps_evidence["benchmark_report"],
        json.dumps(
            {
                "backend": "ascend310b4_acl",
                "processed_frames": 1000,
                "total_elapsed_ms": 95541.356211,
                "end_to_end_fps": 10.466671603,
                "measurement_scope": "full_disk_to_result_file",
                "included_stages": ["image_decode", "pipeline", "yolo_result_write"],
                "competition_fps_eligible": True,
            }
        ),
    )
    for key in ("run_log", "monitor_log", "board_info"):
        _write(fps_evidence[key], f"{key}\n")

    results = {}
    for key in RESULT_KEYS:
        directory = input_root / "results" / key
        _write(directory / "frame_000001.txt", "4 0.5 0.5 0.1 0.1 0.9\n")
        _write(directory / "frame_000002.txt", "")
        results[key] = directory

    om_models = {}
    for key in OM_KEYS:
        path = input_root / "om" / f"{key}.om"
        _write(path, f"{key}-om".encode("ascii"))
        om_models[key] = path

    digests = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in om_models.items()}
    profile = {
        "schema_version": "xa_competition_acceptance_v1",
        "status": "candidate_ready_for_final_freeze",
        "runtime": {
            "sensor": "AUTO",
            "confidence_threshold": 0.25,
            "nms_threshold": 0.45,
            "sensor_minimum_confidence": 0.75,
            "ir_process_mode": "raw",
            "sar_process_mode": "raw",
        },
        "training_provenance": {
            sensor: {
                "base_model_id": f"det_{sensor.lower()}_v1",
                "base_train_mode": "raw",
                "incremental_train_mode": "raw",
                "runtime_mode": "raw",
                "evidence": "declared",
            }
            for sensor in ("IR", "SAR")
        },
        "models": {
            "sensor": {"version": "sensor_v1@1.0.0", "sha256": digests["sensor_v1"]},
            "scene": {"version": "scene_v1@1.0.0", "sha256": digests["scene_v1"]},
            "decision": {"version": "decision_v1@1.0.0", "sha256": digests["decision_v1"]},
        },
        "states": {
            "base": {
                "class_count": 4,
                "prediction_namespace": "base_predictions",
                "detectors": {
                    "IR": {"version": "det_ir_v1@1.0.0", "sha256": digests["det_ir_base"]},
                    "SAR": {"version": "det_sar_v1@1.0.0", "sha256": digests["det_sar_base"]},
                },
            },
            "incremental_candidate": {
                "class_count": 6,
                "prediction_namespace": "incremental_predictions",
                "detectors": {
                    "IR": {"version": "det_ir_inc_v1@1.0.0", "sha256": digests["det_ir_incremental"]},
                    "SAR": {"version": "det_sar_inc_v1@1.0.0", "sha256": digests["det_sar_incremental"]},
                },
            },
        },
        "submission_sets": {
            "base_model_base_test": {"state": "base", "output_directory": "基础模型-基础测试集推理结果"},
            "incremental_model_base_test": {
                "state": "incremental_candidate",
                "output_directory": "增量模型-基础测试集推理结果",
            },
            "incremental_model_incremental_test": {
                "state": "incremental_candidate",
                "output_directory": "增量模型-增量测试集推理结果",
            },
        },
    }
    profile_path = input_root / "competition_acceptance_final.yaml"
    _write(profile_path, json.dumps(profile))
    registry_models = []
    for sensor in ("ir", "sar"):
        registry_models.append(
            {
                "model_id": f"det_{sensor}_v1",
                "version": "1.0.0",
                "owner": "fixture",
                "module": "detection",
                "backend": "pytorch",
                "artifact_path": f"artifacts/models/det_{sensor}_v1/model.pt",
                "dataset_version": "fixture",
                "reproduce_command": "python -m fixture",
            }
        )
    _write(input_root / "model_registry.yaml", json.dumps({"registry_version": "1.0", "models": registry_models}))

    manifest = {
        "schema_version": "xa_final_submission_inputs_v1",
        "acceptance_profile": str(profile_path),
        "identity": {
            "entry_id": "XA-202601-001",
            "organization": "研究院",
            "contact_name": "张三",
            "work_name": "时变智能体",
            "phone": "13800138000",
            "fps_label": "10.47",
        },
        "materials": {key: str(path) for key, path in materials.items()},
        "fps_evidence": {key: str(path) for key, path in fps_evidence.items()},
        "results": {key: str(path) for key, path in results.items()},
        "om_models": {key: str(path) for key, path in om_models.items()},
    }
    manifest_path = input_root / "final_inputs.json"
    _write(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    return {
        "repo_root": repo_root,
        "manifest": manifest_path,
        "output_dir": output_dir,
        "video": materials["demo_video"],
    }


def test_build_final_bundle_uses_official_layout_and_whitelisted_materials(final_inputs: dict[str, Path]) -> None:
    result = build_final_bundle(
        repo_root=final_inputs["repo_root"],
        inputs_manifest=final_inputs["manifest"],
        output_dir=final_inputs["output_dir"],
        build_date="20260912",
    )

    assert result.zip_path.name == "研究院_张三_时变智能体_13800138000.zip"
    with zipfile.ZipFile(result.zip_path) as archive:
        names = set(archive.namelist())
        root = "研究院_张三_时变智能体_13800138000/"
        result_root = root + "XA-202601-001_FPS指标10.47/"
        assert result_root + "基础模型-基础测试集推理结果/目标检测识别模块/frame_000001.txt" in names
        assert result_root + "增量模型-基础测试集推理结果/目标检测识别模块/frame_000002.txt" in names
        assert result_root + "增量模型-增量测试集推理结果/目标检测识别模块/frame_000001.txt" in names
        assert root + "参赛报名表.docx" in names
        assert root + "总体方案设计报告.docx" in names
        assert root + "技术方案PPT.pptx" in names
        assert root + "硬件端运行演示视频.mp4" in names
        assert root + "数据集说明.md" in names
        assert root + "FPS证明/benchmark.json" in names
        assert root + "全部软件程序源代码及说明/源码/README.md" in names
        assert root + "全部软件程序源代码及说明/模型/det_ir_incremental.om" in names
        assert root + "全部软件程序源代码及说明/验收配置.yaml" in names
        assert not any("ground_truth" in name.lower() or "/.git/" in name for name in names)
        checksum_payload = archive.read(root + "SHA256SUMS.txt")
        assert b"\r\n" not in checksum_payload

    validation = validate_final_bundle(result.zip_path)
    assert validation["bundle_status"] == "final_submission_ready"
    assert validation["result_sets"] == 3
    assert validation["om_models"] == 7


def test_build_final_bundle_rejects_missing_required_material(final_inputs: dict[str, Path]) -> None:
    final_inputs["video"].unlink()

    with pytest.raises(BundleError, match="demo_video"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_build_final_bundle_rejects_empty_required_material(final_inputs: dict[str, Path]) -> None:
    final_inputs["video"].write_bytes(b"")

    with pytest.raises(BundleError, match="demo_video.*must not be empty"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_build_final_bundle_rejects_placeholder_identity(final_inputs: dict[str, Path]) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    payload["identity"]["phone"] = "待填写"
    _write(final_inputs["manifest"], json.dumps(payload, ensure_ascii=False, indent=2))

    with pytest.raises(BundleError, match="identity.phone"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_final_bundle_cli_does_not_require_artifact_root(
    final_inputs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    status = main(
        [
            "--repo-root",
            str(final_inputs["repo_root"]),
            "--final-inputs",
            str(final_inputs["manifest"]),
            "--output-dir",
            str(final_inputs["output_dir"]),
            "--build-date",
            "20260912",
        ]
    )

    assert status == 0
    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is True
    assert output["bundle_status"] == "final_submission_ready"


def test_candidate_bundle_cli_reports_missing_artifact_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main(["--output-dir", str(tmp_path / "output")])

    assert status == 2
    output = json.loads(capsys.readouterr().out)
    assert output == {"ok": False, "error": "--artifact-root is required unless --final-inputs is used"}


def test_final_bundle_rejects_unexpected_result_file(final_inputs: dict[str, Path]) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    result_dir = Path(payload["results"]["base_model_base_test"])
    _write(result_dir / "summary.json", "{}\n")

    with pytest.raises(BundleError, match="only flat .txt prediction files"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_final_bundle_rejects_unpaired_base_result_names(final_inputs: dict[str, Path]) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    result_dir = Path(payload["results"]["incremental_model_base_test"])
    (result_dir / "frame_000002.txt").unlink()

    with pytest.raises(BundleError, match="base-test prediction filenames must match"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_final_bundle_rejects_non_competition_fps_scope(final_inputs: dict[str, Path]) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    benchmark_path = Path(payload["fps_evidence"]["benchmark_report"])
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    benchmark["measurement_scope"] = "pipeline_only"
    _write(benchmark_path, json.dumps(benchmark))

    with pytest.raises(BundleError, match="full disk-to-result competition scope"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_final_inputs_example_declares_every_required_slot() -> None:
    example = json.loads(
        (REPOSITORY_ROOT / "configs" / "final_submission_inputs.example.json").read_text(encoding="utf-8")
    )

    assert example["schema_version"] == "xa_final_submission_inputs_v1"
    assert example["acceptance_profile"]
    assert set(example["identity"]) == {
        "entry_id",
        "organization",
        "contact_name",
        "work_name",
        "phone",
        "fps_label",
    }
    assert set(example["materials"]) == {
        "registration_form",
        "overall_design_report",
        "technical_presentation",
        "execution_guide",
        "demo_video",
        "dataset_description",
    }
    assert set(example["fps_evidence"]) == {"benchmark_report", "run_log", "monitor_log", "board_info"}
    assert set(example["results"]) == set(RESULT_KEYS)
    assert set(example["om_models"]) == set(OM_KEYS)


def test_final_bundle_rejects_unknown_manifest_section(final_inputs: dict[str, Path]) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    payload["extra_files"] = ["D:/must/not/be/silently/collected.zip"]
    _write(final_inputs["manifest"], json.dumps(payload, ensure_ascii=False))

    with pytest.raises(BundleError, match="unsupported top-level entries"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_final_bundle_rejects_pending_acceptance_profile(final_inputs: dict[str, Path]) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    profile_path = Path(payload["acceptance_profile"])
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["status"] = "candidate_pending_official_metrics"
    _write(profile_path, json.dumps(profile))

    with pytest.raises(BundleError, match="not ready for final submission"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )


def test_final_bundle_accepts_submission_ready_profile_and_declares_metrics_pending(
    final_inputs: dict[str, Path],
) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    profile_path = Path(payload["acceptance_profile"])
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["status"] = "submission_ready_pending_official_scoring"
    _write(profile_path, json.dumps(profile))

    result = build_final_bundle(
        repo_root=final_inputs["repo_root"],
        inputs_manifest=final_inputs["manifest"],
        output_dir=final_inputs["output_dir"],
        build_date="20260912",
    )

    with zipfile.ZipFile(result.zip_path) as archive:
        manifest = json.loads(archive.read("研究院_张三_时变智能体_13800138000/PACKAGE_MANIFEST.json"))
    assert manifest["acceptance_profile"]["status"] == "submission_ready_pending_official_scoring"
    assert manifest["official_metrics_status"] == "pending_organizer_scoring"


def test_final_bundle_rejects_om_hash_outside_acceptance_profile(final_inputs: dict[str, Path]) -> None:
    payload = json.loads(final_inputs["manifest"].read_text(encoding="utf-8"))
    Path(payload["om_models"]["det_ir_incremental"]).write_bytes(b"different-om")

    with pytest.raises(BundleError, match="det_ir_incremental SHA256 does not match"):
        build_final_bundle(
            repo_root=final_inputs["repo_root"],
            inputs_manifest=final_inputs["manifest"],
            output_dir=final_inputs["output_dir"],
            build_date="20260912",
        )
