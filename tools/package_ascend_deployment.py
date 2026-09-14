"""Build a deterministic, model-free runtime package for Ascend 310B4 inference."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zipfile


_RUNTIME_FILES = (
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
    "pipeline/factory.py",
    "pipeline/model_registry.py",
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
)


@dataclass(frozen=True, slots=True)
class AscendDeploymentPackage:
    archive_path: Path
    sha256_path: Path
    sha256: str


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def build_ascend_deployment_package(*, source_root: Path, output_dir: Path) -> AscendDeploymentPackage:
    """Archive exactly the Torch-free Python runtime files needed on the board."""

    entries: dict[str, bytes] = {}
    for relative in _RUNTIME_FILES:
        source = source_root / relative
        if not source.is_file():
            raise FileNotFoundError(f"required Ascend runtime source does not exist: {source}")
        content = source.read_bytes()
        if source.suffix == ".sh":
            content = content.replace(b"\r\n", b"\n")
        entries[f"runtime_code/{relative}"] = content
    manifest = {
        "format_version": 1,
        "target": {"architecture": "aarch64", "python": "3.10", "soc": "Ascend310B4"},
        "files": {
            name: {"size": len(content), "sha256": _sha256(content)}
            for name, content in sorted(entries.items())
        },
    }
    entries["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "ascend310b4-formal-pipeline-runtime.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, entries[name])
    digest = _sha256(archive_path.read_bytes())
    sha256_path = output_dir / f"{archive_path.name}.sha256.txt"
    sha256_path.write_bytes(f"{digest}  {archive_path.name}\n".encode("ascii"))
    return AscendDeploymentPackage(archive_path, sha256_path, digest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_ascend_deployment_package(source_root=args.source_root, output_dir=args.output)
    print(json.dumps({"ok": True, "archive": str(result.archive_path), "sha256": result.sha256}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
