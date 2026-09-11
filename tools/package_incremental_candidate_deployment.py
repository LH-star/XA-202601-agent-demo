"""Package six-class incremental detector candidates for Ascend 310B4 validation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
import zipfile

import numpy as np
import yaml


_REQUIRED_CANDIDATE_STATUS = "not_promotable_pending_official_new_map50_and_krr"
_REQUIRED_REFERENCE_FILES = (
    "model.onnx",
    "model_spec.yaml",
    "reference_input.npy",
    "reference_output.npy",
    "reference_metadata.json",
    "onnx_check.json",
)


class CandidatePackageError(ValueError):
    """Raised when a candidate deployment package lacks verifiable evidence."""


@dataclass(frozen=True, slots=True)
class IncrementalCandidatePackage:
    archive_path: Path
    sha256_path: Path
    sha256: str


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CandidatePackageError(f"unable to read candidate model spec: {path}") from exc
    if not isinstance(value, dict):
        raise CandidatePackageError(f"candidate model spec must be a YAML object: {path}")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CandidatePackageError(f"unable to read candidate reference metadata: {path}") from exc
    if not isinstance(value, dict):
        raise CandidatePackageError(f"candidate reference metadata must be a JSON object: {path}")
    return value


def _non_empty_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CandidatePackageError(f"{field_name} must be a non-empty string")
    return value.strip()


def _sha256_text(value: object, field_name: str) -> str:
    result = _non_empty_string(value, field_name)
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result.lower()):
        raise CandidatePackageError(f"{field_name} must be a SHA256 hex digest")
    return result.lower()


def _class_names(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise CandidatePackageError(f"{field_name} must be a non-empty list")
    names = tuple(_non_empty_string(item, field_name) for item in value)
    if len(set(names)) != len(names):
        raise CandidatePackageError(f"{field_name} must not contain duplicates")
    if len(names) != 6:
        raise CandidatePackageError(f"{field_name} must contain exactly six classes")
    return names


def _read_candidate(directory: Path, expected_sensor: str) -> tuple[str, dict[str, bytes], tuple[str, ...]]:
    for name in _REQUIRED_REFERENCE_FILES:
        if not (directory / name).is_file():
            raise CandidatePackageError(f"candidate artifact is missing: {directory / name}")
    spec = _load_yaml(directory / "model_spec.yaml")
    metadata = _load_json(directory / "reference_metadata.json")
    model_id = _non_empty_string(spec.get("model_id"), "model_id")
    if _non_empty_string(spec.get("candidate_status"), "candidate_status") != _REQUIRED_CANDIDATE_STATUS:
        raise CandidatePackageError("candidate_status does not preserve the official promotion boundary")
    _non_empty_string(spec.get("reference_source"), "reference_source")
    _sha256_text(spec.get("reference_source_sha256"), "reference_source_sha256")
    spec_classes = _class_names(spec.get("class_names"), "class_names")
    if _non_empty_string(metadata.get("sensor_type"), "reference metadata sensor_type") != expected_sensor:
        raise CandidatePackageError(f"reference metadata sensor_type must be {expected_sensor}")
    if tuple(metadata.get("class_names", ())) != spec_classes:
        raise CandidatePackageError("reference metadata class_names must match model spec")
    model_sha256 = _sha256_file(directory / "model.onnx")
    if _sha256_text(spec.get("sha256"), "spec sha256") != model_sha256:
        raise CandidatePackageError("model spec SHA256 does not match model.onnx")
    if _sha256_text(metadata.get("onnx_sha256"), "reference metadata onnx_sha256") != model_sha256:
        raise CandidatePackageError("reference metadata ONNX SHA256 does not match model.onnx")
    if _sha256_text(metadata.get("source_image_sha256"), "reference metadata source_image_sha256") != _sha256_text(
        spec.get("reference_source_sha256"), "reference_source_sha256"
    ):
        raise CandidatePackageError("reference metadata source image SHA256 does not match model spec")
    input_value = np.load(directory / "reference_input.npy", allow_pickle=False)
    output_value = np.load(directory / "reference_output.npy", allow_pickle=False)
    if input_value.shape != (1, 3, 640, 640) or input_value.dtype != np.float32 or not np.isfinite(input_value).all():
        raise CandidatePackageError("reference input must be finite float32 [1, 3, 640, 640]")
    if (
        output_value.ndim != 3
        or output_value.shape[0] != 1
        or output_value.shape[1] != len(spec_classes) + 4
        or output_value.dtype != np.float32
        or not np.isfinite(output_value).all()
    ):
        raise CandidatePackageError("reference output does not match the six-class YOLO tensor contract")
    files = {name: (directory / name).read_bytes() for name in _REQUIRED_REFERENCE_FILES}
    return model_id, files, spec_classes


def _board_commands(ir_model_id: str, sar_model_id: str) -> bytes:
    text = f"""# Extract this archive under /root/xa-202601. Do not overwrite the base four-class OMs.
# ATC must run in the CANN base Python environment, not /root/xa-202601/venv.
set -o pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TE_PARALLEL_COMPILER=1
export TBE_PARALLEL_COMPILER=0

atc --model=/root/xa-202601/candidates/models/{ir_model_id}.onnx --framework=5 --output=/root/xa-202601/om/{ir_model_id} --input_shape=\"images:1,3,640,640\" --input_format=NCHW --soc_version=Ascend310B4 2>&1 | tee /root/xa-202601/logs/{ir_model_id}_atc.log
atc --model=/root/xa-202601/candidates/models/{sar_model_id}.onnx --framework=5 --output=/root/xa-202601/om/{sar_model_id} --input_shape=\"images:1,3,640,640\" --input_format=NCHW --soc_version=Ascend310B4 2>&1 | tee /root/xa-202601/logs/{sar_model_id}_atc.log

# Run raw tensor capture first. FP16 OM output may not meet strict FP32 tensor tolerance.
# XA_RUNTIME_CODE_DIR must point to the extracted current formal Pipeline runtime_code.
# Do not replace it with a historical formal_pipeline_vN directory name.
source /root/xa-202601/venv/bin/activate
test -n "${{XA_RUNTIME_CODE_DIR:-}}" || {{ echo "XA_RUNTIME_CODE_DIR must point to the extracted current formal Pipeline runtime_code"; exit 2; }}
test -d "$XA_RUNTIME_CODE_DIR" || {{ echo "XA_RUNTIME_CODE_DIR does not exist: $XA_RUNTIME_CODE_DIR"; exit 2; }}
export PYTHONPATH="$XA_RUNTIME_CODE_DIR:${{PYTHONPATH:-}}"
python -m tools.check_ascend_parity --mode tensor --model /root/xa-202601/om/{ir_model_id}.om --input /root/xa-202601/candidates/references/{ir_model_id}_input.npy --expected /root/xa-202601/candidates/references/{ir_model_id}_expected_output.npy --actual-output /root/xa-202601/logs/{ir_model_id}_actual.npy --output /root/xa-202601/logs/{ir_model_id}_raw_parity.json || true
python -m tools.check_ascend_parity --mode yolo-semantic --expected /root/xa-202601/candidates/references/{ir_model_id}_expected_output.npy --actual /root/xa-202601/logs/{ir_model_id}_actual.npy --class-count 6 --output /root/xa-202601/logs/{ir_model_id}_semantic_parity.json
python -m tools.check_ascend_parity --mode tensor --model /root/xa-202601/om/{sar_model_id}.om --input /root/xa-202601/candidates/references/{sar_model_id}_input.npy --expected /root/xa-202601/candidates/references/{sar_model_id}_expected_output.npy --actual-output /root/xa-202601/logs/{sar_model_id}_actual.npy --output /root/xa-202601/logs/{sar_model_id}_raw_parity.json || true
python -m tools.check_ascend_parity --mode yolo-semantic --expected /root/xa-202601/candidates/references/{sar_model_id}_expected_output.npy --actual /root/xa-202601/logs/{sar_model_id}_actual.npy --class-count 6 --output /root/xa-202601/logs/{sar_model_id}_semantic_parity.json

# Candidate validation is not model promotion.
"""
    return text.replace("\r\n", "\n").encode("utf-8")


def build_incremental_candidate_package(
    *,
    ir_model_dir: Path,
    sar_model_dir: Path,
    output_dir: Path,
) -> IncrementalCandidatePackage:
    """Create a deterministic, no-training-payload candidate archive."""

    ir_id, ir_files, ir_classes = _read_candidate(ir_model_dir, "IR")
    sar_id, sar_files, sar_classes = _read_candidate(sar_model_dir, "SAR")
    if ir_classes != sar_classes:
        raise CandidatePackageError("IR and SAR candidate class_names must match")
    entries: dict[str, bytes] = {"RUN_ON_BOARD.txt": _board_commands(ir_id, sar_id)}
    for model_id, files in ((ir_id, ir_files), (sar_id, sar_files)):
        entries[f"models/{model_id}.onnx"] = files["model.onnx"]
        entries[f"models/{model_id}_spec.yaml"] = files["model_spec.yaml"]
        entries[f"references/{model_id}_input.npy"] = files["reference_input.npy"]
        entries[f"references/{model_id}_expected_output.npy"] = files["reference_output.npy"]
        entries[f"references/{model_id}_metadata.json"] = files["reference_metadata.json"]
        entries[f"reports/{model_id}_onnx_check.json"] = files["onnx_check.json"]
    manifest = {
        "format_version": 2,
        "candidate_status": _REQUIRED_CANDIDATE_STATUS,
        "class_count": len(ir_classes),
        "class_names": list(ir_classes),
        "files": {
            name: {"size": len(content), "sha256": _sha256_bytes(content)}
            for name, content in sorted(entries.items())
        },
    }
    entries["manifest.json"] = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "ascend310b4-incremental-round-1-candidates.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, entries[name])
    digest = _sha256_file(archive_path)
    sha256_path = output_dir / f"{archive_path.name}.sha256.txt"
    sha256_path.write_text(f"{digest}  {archive_path.name}\n", encoding="ascii")
    return IncrementalCandidatePackage(archive_path, sha256_path, digest)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ir-model-dir", required=True, type=Path)
    parser.add_argument("--sar-model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = build_incremental_candidate_package(
            ir_model_dir=args.ir_model_dir,
            sar_model_dir=args.sar_model_dir,
            output_dir=args.output,
        )
    except (CandidatePackageError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(json.dumps({"ok": True, "archive": str(result.archive_path), "sha256": result.sha256}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
