from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_IDS = (
    "sensor_v1",
    "scene_v1",
    "decision_v1",
    "det_ir_v1",
    "det_sar_v1",
    "det_ir_opt_v1_inc_r2_round_1_candidate",
    "det_sar_opt_v1_inc_r2_round_1_candidate",
)


def _models(release_model: type[object]) -> tuple[object, ...]:
    return tuple(
        release_model(
            model_id=model_id,
            path=f"/root/xa-202601/om/{model_id}.om",
            sha256=char * 64,
            version=f"{model_id}@1.0.0",
        )
        for model_id, char in zip(EXPECTED_MODEL_IDS, "1234567", strict=True)
    )


def _build_package(tmp_path: Path):
    from tools.package_ascend_release_freeze import ReleaseModel, build_release_package

    return build_release_package(
        evidence_path=REPOSITORY_ROOT / "docs" / "metrics" / "ascend_auto_v8_optimized_base_run2.json",
        output_dir=tmp_path / "release",
        runtime_dir="/root/xa-202601/app/formal_pipeline_v7/runtime_code",
        cann_root="/usr/local/Ascend/ascend-toolkit/7.0.RC1",
        models=_models(ReleaseModel),
        source_revision="8b1a32e",
    )


def test_package_contains_only_manifest_and_standalone_verifier(tmp_path: Path) -> None:
    result = _build_package(tmp_path)

    with zipfile.ZipFile(result.archive_path) as archive:
        assert archive.namelist() == ["ascend_release_v1.json", "verify_ascend_release.py"]
        assert not any(name.endswith((".om", ".onnx", ".pt", ".png", ".npy")) for name in archive.namelist())
        manifest = json.loads(archive.read("ascend_release_v1.json"))

    assert manifest["candidate_status"] == "unpromoted_pending_official_new_map50_and_krr"
    assert tuple(item["model_id"] for item in manifest["models"]) == EXPECTED_MODEL_IDS
    assert manifest["evidence_schema_version"] == "xa_ascend310b4_auto_v8"
    assert result.sha256_path.read_text(encoding="ascii").startswith(result.sha256)


@pytest.mark.parametrize("bad_sha, duplicate_id", [("bad", False), ("e" * 64, True)])
def test_package_rejects_invalid_model_declarations(
    tmp_path: Path,
    bad_sha: str,
    duplicate_id: bool,
) -> None:
    from tools.package_ascend_release_freeze import ReleaseModel, ReleasePackageError, build_release_package

    models = list(_models(ReleaseModel))
    last = models[-1]
    models[-1] = ReleaseModel(
        model_id="sensor_v1" if duplicate_id else last.model_id,
        path=last.path,
        sha256=bad_sha,
        version=last.version,
    )

    with pytest.raises(ReleasePackageError):
        build_release_package(
            evidence_path=REPOSITORY_ROOT / "docs" / "metrics" / "ascend_auto_v8_optimized_base_run2.json",
            output_dir=tmp_path / "release",
            runtime_dir="/root/runtime",
            cann_root="/root/cann",
            models=tuple(models),
            source_revision="8b1a32e",
        )


def test_standalone_verifier_passes_then_reports_hash_mismatch(tmp_path: Path) -> None:
    package = _build_package(tmp_path)
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(package.archive_path) as archive:
        archive.extractall(unpacked)

    manifest_path = unpacked / "ascend_release_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    board_root = tmp_path / "board"
    manifest["runtime_dir"] = str(board_root / "runtime")
    manifest["cann_root"] = str(board_root / "cann")
    (board_root / "runtime").mkdir(parents=True)
    (board_root / "cann").mkdir(parents=True)
    for index, model in enumerate(manifest["models"]):
        model_path = board_root / "om" / f"{index}.om"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        contents = bytes([index]) * (index + 1)
        model_path.write_bytes(contents)
        model["path"] = str(model_path)
        model["sha256"] = hashlib.sha256(contents).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    command = [
        sys.executable,
        str(unpacked / "verify_ascend_release.py"),
        "--manifest",
        str(manifest_path),
        "--skip-environment",
    ]
    passed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert passed.returncode == 0, passed.stderr
    assert json.loads(passed.stdout)["status"] == "pass"

    Path(manifest["models"][0]["path"]).write_bytes(b"changed")
    failed = subprocess.run(command, check=False, capture_output=True, text=True)
    report = json.loads(failed.stdout)
    assert failed.returncode == 2
    assert report["status"] == "fail"
    assert report["models"][0]["status"] == "sha256_mismatch"


def test_standalone_verifier_reports_invalid_manifest_as_strict_json(tmp_path: Path) -> None:
    package = _build_package(tmp_path)
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(package.archive_path) as archive:
        archive.extractall(unpacked)
    manifest_path = unpacked / "ascend_release_v1.json"
    manifest_path.write_text(json.dumps({"schema_version": "xa_ascend_release_v1"}), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(unpacked / "verify_ascend_release.py"), "--manifest", str(manifest_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert result.stderr == ""
    assert json.loads(result.stdout)["status"] == "fail"
