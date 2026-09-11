"""Packaging checks for real-image incremental candidate deployment evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import yaml


_CLASSES = ["soldier", "small_aircraft", "warship", "tank", "patrol_boat", "armored_vehicle"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_candidate(directory: Path, sensor: str, *, reference_source: bool = True) -> None:
    directory.mkdir(parents=True)
    onnx_path = directory / "model.onnx"
    onnx_path.write_bytes(f"{sensor}-onnx".encode("ascii"))
    np.save(directory / "reference_input.npy", np.zeros((1, 3, 640, 640), dtype=np.float32))
    np.save(directory / "reference_output.npy", np.zeros((1, 10, 2), dtype=np.float32))
    metadata = {
        "sensor_type": sensor,
        "onnx_sha256": _sha256(onnx_path),
        "source_image_sha256": "a" * 64,
        "class_names": _CLASSES,
    }
    (directory / "reference_metadata.json").write_text(
        json.dumps(metadata, sort_keys=True), encoding="utf-8"
    )
    (directory / "onnx_check.json").write_text("{}\n", encoding="utf-8")
    spec = {
        "model_id": f"det_{sensor.lower()}_candidate",
        "sha256": _sha256(onnx_path),
        "candidate_status": "not_promotable_pending_official_new_map50_and_krr",
        "class_names": _CLASSES,
        "runtime_check": {
            "input": f"artifacts/models/incremental/round_1/{sensor.lower()}/reference_input.npy",
            "output": f"artifacts/models/incremental/round_1/{sensor.lower()}/reference_output.npy",
        },
    }
    if reference_source:
        spec["reference_source"] = f"{sensor.lower()}_r2_inc_forest_000001.png"
        spec["reference_source_sha256"] = "a" * 64
    (directory / "model_spec.yaml").write_text(
        yaml.safe_dump(spec, sort_keys=False), encoding="utf-8"
    )


def test_package_candidate_contains_real_image_evidence_without_training_payload(tmp_path: Path) -> None:
    from tools.package_incremental_candidate_deployment import build_incremental_candidate_package

    ir = tmp_path / "ir"
    sar = tmp_path / "sar"
    _write_candidate(ir, "IR")
    _write_candidate(sar, "SAR")

    result = build_incremental_candidate_package(
        ir_model_dir=ir,
        sar_model_dir=sar,
        output_dir=tmp_path / "package",
    )

    with zipfile.ZipFile(result.archive_path) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
    assert "models/det_ir_candidate.onnx" in names
    assert "models/det_sar_candidate.onnx" in names
    assert "references/det_ir_candidate_input.npy" in names
    assert "references/det_sar_candidate_metadata.json" in names
    assert "RUN_ON_BOARD.txt" in names
    assert all(not name.endswith(".pt") for name in names)
    assert all(not name.endswith(".png") for name in names)
    assert manifest["class_count"] == 6
    assert manifest["candidate_status"] == "not_promotable_pending_official_new_map50_and_krr"


def test_package_board_commands_require_explicit_runtime_directory(tmp_path: Path) -> None:
    """Candidate commands must not bind board execution to a retired runtime path."""
    from tools.package_incremental_candidate_deployment import build_incremental_candidate_package

    ir = tmp_path / "ir"
    sar = tmp_path / "sar"
    _write_candidate(ir, "IR")
    _write_candidate(sar, "SAR")

    result = build_incremental_candidate_package(
        ir_model_dir=ir,
        sar_model_dir=sar,
        output_dir=tmp_path / "package",
    )

    with zipfile.ZipFile(result.archive_path) as archive:
        commands = archive.read("RUN_ON_BOARD.txt").decode("utf-8")

    assert "formal_pipeline_v5" not in commands
    assert "XA_RUNTIME_CODE_DIR" in commands
    assert "must point to the extracted current formal Pipeline runtime_code" in commands
    assert "set -o pipefail" in commands
    assert "tee /root/xa-202601/logs/det_ir_candidate_atc.log" in commands
    assert "tee /root/xa-202601/logs/det_sar_candidate_atc.log" in commands
    assert "--actual-output /root/xa-202601/logs/det_sar_candidate_actual.npy" in commands
    assert "--output /root/xa-202601/logs/det_sar_candidate_semantic_parity.json" in commands


def test_package_candidate_rejects_spec_without_real_image_provenance(tmp_path: Path) -> None:
    from tools.package_incremental_candidate_deployment import CandidatePackageError, build_incremental_candidate_package

    ir = tmp_path / "ir"
    sar = tmp_path / "sar"
    _write_candidate(ir, "IR", reference_source=False)
    _write_candidate(sar, "SAR")

    with pytest.raises(CandidatePackageError, match="reference_source"):
        build_incremental_candidate_package(
            ir_model_dir=ir,
            sar_model_dir=sar,
            output_dir=tmp_path / "package",
        )
