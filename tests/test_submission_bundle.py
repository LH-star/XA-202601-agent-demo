from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

from tools.build_submission_bundle import (
    BundleError,
    build_bundle,
    formal_resource_statuses,
    validate_bundle,
)


FORMAL_MODEL_IDS = (
    "scene_v1",
    "scene_v1_onnx",
    "decision_v1",
    "decision_v1_onnx",
    "det_ir_v1",
    "det_ir_v1_onnx",
    "det_sar_v1",
    "det_sar_v1_onnx",
)


def test_formal_resource_statuses_ignores_registry_models_not_shipped_in_bundle() -> None:
    resources = [
        {"model_id": model_id, "status": "present"}
        for model_id in FORMAL_MODEL_IDS
    ] + [
        {"model_id": "sensor_v1", "status": "missing"},
        {"model_id": "det_ir_opt_v1", "status": "missing"},
    ]

    assert formal_resource_statuses(resources) == [
        {"model_id": model_id, "status": "present"}
        for model_id in FORMAL_MODEL_IDS
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


@pytest.fixture
def bundle_fixture(tmp_path: Path) -> dict[str, Path]:
    repo_root = tmp_path / "repo"
    artifact_root = tmp_path / "artifacts_root"
    output_dir = tmp_path / "output"
    repo_root.mkdir()

    _write(repo_root / "README.md", "# XA fixture\n")
    _write(repo_root / "requirements.txt", "pyyaml\n")
    _write(repo_root / "tools" / "run_formal_pipeline.py", "# source fixture\n")

    models = []
    for model_id in FORMAL_MODEL_IDS:
        suffix = ".onnx" if model_id.endswith("_onnx") else ".pth"
        artifact_path = Path("artifacts") / "models" / model_id / f"model{suffix}"
        model_path = artifact_root / artifact_path
        _write(model_path, f"{model_id}-artifact".encode("ascii"))
        models.append(
            {
                "model_id": model_id,
                "backend": "onnxruntime_cpu" if suffix == ".onnx" else "pytorch",
                "artifact_path": artifact_path.as_posix(),
                "sha256": _sha256(model_path),
            }
        )
    _write(repo_root / "configs" / "model_registry.yaml", yaml.safe_dump({"models": models}, sort_keys=False))

    bundle_id = "incremental_round_1_retrained"
    incremental_metrics = {
        "retrained_candidate": {
            "bundle": {"bundle_id": bundle_id, "verified": True},
            "saturation_gate": {"status": "passed"},
            "promotion": {"promoted": False},
        },
        "official_metrics": {"status": "not_measured", "new_map50": None, "krr": None},
    }
    _write(
        repo_root / "docs" / "metrics" / "incremental_round_1_gpu_handoff.json",
        json.dumps(incremental_metrics, ensure_ascii=False),
    )
    candidate_root = artifact_root / "artifacts" / "imported_gpu_runs" / "incremental_round_1" / bundle_id
    _write(candidate_root / "handoff_manifest.json", "{}")
    _write(candidate_root / "verification_report.json", "{}")
    _write(candidate_root / "payload" / "ir" / "candidate_round_1.pt", b"ir candidate")
    _write(candidate_root / "payload" / "sar" / "candidate_round_1.pt", b"sar candidate")
    _write(
        artifact_root
        / "artifacts"
        / "imported_gpu_runs"
        / "incremental_round_1"
        / "initial_rejected"
        / "payload"
        / "ir"
        / "candidate_round_1.pt",
        b"rejected candidate",
    )

    samples = artifact_root / "artifacts" / "yolo_dataset" / "images" / "test"
    _write(samples / "ir_r1_base_air_000001.png", b"ir smoke image")
    _write(samples / "sar_r1_base_forest_000050.png", b"sar smoke image")
    _write(samples / "ir_r1_base_air_000001.txt", "must not ship label")
    _write(artifact_root / "artifacts" / "yolo_dataset" / "images" / "train" / "private.png", b"private")
    _write(artifact_root / "video.mp4", b"video")
    _write(artifact_root / "model.om", b"om")

    subprocess.run(["git", "init"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.invalid"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Bundle Fixture"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "fixture"], cwd=repo_root, check=True, capture_output=True)
    return {"repo_root": repo_root, "artifact_root": artifact_root, "output_dir": output_dir}


def test_build_bundle_contains_verified_resources_and_excludes_private_inputs(bundle_fixture: dict[str, Path]) -> None:
    result = build_bundle(
        repo_root=bundle_fixture["repo_root"],
        artifact_root=bundle_fixture["artifact_root"],
        output_dir=bundle_fixture["output_dir"],
        build_date="20260827",
    )

    assert result.zip_path.is_file()
    assert result.sha256_path.is_file()
    with zipfile.ZipFile(result.zip_path) as archive:
        names = set(archive.namelist())

    root = "XA-202601_submission_bundle_20260827/"
    assert root + "README.md" in names
    assert root + "configs/model_registry.yaml" in names
    assert root + "artifacts/models/scene_v1/model.pth" in names
    assert root + "candidates/incremental_round_1/payload/ir/candidate_round_1.pt" in names
    assert root + "examples/inputs/ir_smoke.png" in names
    assert root + "PACKAGE_MANIFEST.json" in names
    assert root + "SHA256SUMS.txt" in names
    assert root + "参赛包说明.md" in names
    assert not any("initial_rejected" in name for name in names)
    assert not any(name.endswith((".mp4", ".avi", ".om")) for name in names)
    assert not any("artifacts/yolo_dataset/images/train" in name for name in names)
    assert not any(name.endswith(".txt") and "examples/inputs" in name for name in names)

    report = validate_bundle(result.zip_path)
    assert report["file_count"] == result.file_count
    assert report["video_included"] is False
    assert report["official_incremental_metrics"] == "not_measured"
    assert report["ascend_310b_validation"] == "verified_external_evidence_not_embedded"


def test_validate_bundle_rejects_checksum_tampering(bundle_fixture: dict[str, Path], tmp_path: Path) -> None:
    result = build_bundle(
        repo_root=bundle_fixture["repo_root"],
        artifact_root=bundle_fixture["artifact_root"],
        output_dir=bundle_fixture["output_dir"],
        build_date="20260827",
    )
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(result.zip_path) as source, zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            payload = source.read(item.filename)
            if item.filename.endswith("README.md"):
                payload += b"tampered"
            target.writestr(item, payload)

    with pytest.raises(BundleError, match="SHA256 mismatch"):
        validate_bundle(tampered)
