from __future__ import annotations

import json
from pathlib import Path
import os
import subprocess
import sys
import zipfile


def test_ascend_deployment_package_contains_only_runtime_code_and_manifest(tmp_path: Path) -> None:
    from tools.package_ascend_deployment import build_ascend_deployment_package

    source = tmp_path / "source"
    for relative in (
        "common/__init__.py",
        "common/contracts.py",
        "common/contracts_v1.py",
        "common/errors.py",
        "common/interfaces.py",
        "common/serialization.py",
        "configs/competition_acceptance_v1.yaml",
        "configs/competition_acceptance_v2.yaml",
        "configs/competition_acceptance_v3.yaml",
        "configs/competition_acceptance_v4.yaml",
        "configs/model_registry.yaml",
        "decision/__init__.py",
        "decision/features.py",
        "decision/quality_baseline.py",
        "detection/__init__.py",
        "detection/baseline.py",
        "detection/onnx_backend.py",
        "detection/nms.py",
        "detection/preprocessing.py",
        "data_pipeline/__init__.py",
        "data_pipeline/augmentation_ir.py",
        "data_pipeline/augmentation_sar.py",
        "data_pipeline/image_processing.py",
        "incremental/__init__.py",
        "incremental/buffer.py",
        "pipeline/__init__.py",
        "pipeline/ascend_formal.py",
        "pipeline/controller.py",
        "pipeline/factory.py",
        "pipeline/model_registry.py",
        "pipeline/formal.py",
        "pipeline/preprocessing.py",
        "pipeline/router.py",
        "pipeline/v1_controller.py",
        "scene_understanding/__init__.py",
        "scene_understanding/numpy_preprocessing.py",
        "scene_understanding/sensor_resolver.py",
        "deployment/__init__.py",
        "deployment/acceptance.py",
        "deployment/official_evaluation.py",
        "deployment/submission.py",
        "deployment/run_fallback.sh",
        "deployment/run_fused_fallback.sh",
        "deployment/ascend/__init__.py",
        "deployment/ascend/acl_bindings.py",
        "deployment/ascend/runtime.py",
        "deployment/ascend/scene_adapter.py",
        "deployment/ascend/sensor_adapter.py",
        "deployment/ascend/decision_adapter.py",
        "deployment/ascend/detector_adapter.py",
        "deployment/ascend/lazy_detector.py",
        "deployment/ascend/partition_detector.py",
        "deployment/ascend/parity.py",
        "deployment/ascend/pipeline_benchmark.py",
        "tools/__init__.py",
        "tools/benchmark_ascend_pipeline.py",
        "tools/_ascend_submission.py",
        "tools/benchmark_ascend_submission.py",
        "tools/check_ascend_parity.py",
        "tools/check_base_batch.py",
        "tools/evaluate_official_submission.py",
        "tools/run_ascend_pipeline.py",
        "tools/run_ascend_submission.py",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative}\n", encoding="utf-8")

    (source / "deployment/run_fallback.sh").write_bytes(b"#!/bin/bash\r\necho ok\r\n")
    result = build_ascend_deployment_package(source_root=source, output_dir=tmp_path / "output")

    with zipfile.ZipFile(result.archive_path) as archive:
        names = archive.namelist()
        assert archive.read("runtime_code/deployment/run_fallback.sh") == b"#!/bin/bash\necho ok\n"
        assert names == sorted(names)
        assert "runtime_code/tools/benchmark_ascend_pipeline.py" in names
        assert "runtime_code/tools/run_ascend_pipeline.py" in names
        assert "runtime_code/tools/check_ascend_parity.py" in names
        assert "runtime_code/tools/run_ascend_submission.py" in names
        assert "runtime_code/tools/benchmark_ascend_submission.py" in names
        assert "runtime_code/deployment/ascend/parity.py" in names
        assert "runtime_code/deployment/ascend/sensor_adapter.py" in names
        assert "runtime_code/deployment/submission.py" in names
        assert "runtime_code/deployment/acceptance.py" in names
        assert "runtime_code/deployment/official_evaluation.py" in names
        assert "runtime_code/tools/evaluate_official_submission.py" in names
        assert "runtime_code/data_pipeline/image_processing.py" in names
        assert "runtime_code/configs/competition_acceptance_v1.yaml" in names
        assert "runtime_code/configs/competition_acceptance_v2.yaml" in names
        assert "runtime_code/configs/competition_acceptance_v3.yaml" in names
        assert "runtime_code/configs/competition_acceptance_v4.yaml" in names
        assert "runtime_code/deployment/run_fused_fallback.sh" in names
        assert "runtime_code/deployment/ascend/partition_detector.py" in names
        assert "runtime_code/scene_understanding/sensor_resolver.py" in names
        assert not any(name.endswith((".onnx", ".om", ".pt", ".pth")) for name in names)
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["target"] == {"architecture": "aarch64", "python": "3.10", "soc": "Ascend310B4"}
        assert manifest["files"]["runtime_code/pipeline/ascend_formal.py"]["sha256"]

    assert result.sha256_path.read_text(encoding="utf-8").startswith(result.sha256)
    assert result.sha256_path.read_bytes() == f"{result.sha256}  {result.archive_path.name}\n".encode("ascii")


def test_real_runtime_package_imports_board_entrypoint_without_torch(tmp_path: Path) -> None:
    from tools.package_ascend_deployment import build_ascend_deployment_package

    source_root = Path(__file__).resolve().parents[1]
    result = build_ascend_deployment_package(source_root=source_root, output_dir=tmp_path / "output")
    with zipfile.ZipFile(result.archive_path) as archive:
        archive.extractall(tmp_path / "runtime")
    script = """
import builtins
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise ModuleNotFoundError('torch must not be imported by board runtime')
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
import tools.run_ascend_pipeline
import tools.run_ascend_submission
import tools.benchmark_ascend_submission
import tools.check_base_batch
print('board runtime import ok')
"""
    environment = os.environ | {"PYTHONPATH": str(tmp_path / "runtime" / "runtime_code")}
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "board runtime import ok" in completed.stdout
