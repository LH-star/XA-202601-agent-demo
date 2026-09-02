"""Validate a formal ONNX handoff and build an auditable ATC command."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shlex
import subprocess
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

import yaml

from pipeline.model_registry import load_model_registry


_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SOC_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_INPUT_FORMATS = {"NCHW", "ND"}


class DeploymentSpecError(ValueError):
    """Raised when a deployment spec cannot safely drive ATC conversion."""


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class DeploymentSpec:
    source_path: Path
    spec_version: str
    model_id: str
    registry_model_id: str
    model_version: str
    artifact_path: Path
    sha256: str
    opset_version: int
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    input_format: str
    framework: int


def _required_text(raw: Mapping[str, Any], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise DeploymentSpecError(f"{field} must be a non-empty string")
    return value.strip()


def _portable_artifact_path(value: Any) -> Path:
    if not isinstance(value, str) or not value.strip() or "\\" in value:
        raise DeploymentSpecError("artifact_path must be a repository-relative POSIX path")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts:
        raise DeploymentSpecError("artifact_path must be a repository-relative POSIX path")
    if tuple(posix.parts[:2]) != ("artifacts", "models"):
        raise DeploymentSpecError("artifact_path must be under artifacts/models")
    return Path(*posix.parts)


def _parse_tensors(raw: Any, field: str) -> tuple[TensorSpec, ...]:
    if not isinstance(raw, list) or not raw:
        raise DeploymentSpecError(f"{field} must be a non-empty list")
    parsed: list[TensorSpec] = []
    for index, value in enumerate(raw):
        if not isinstance(value, dict):
            raise DeploymentSpecError(f"{field}[{index}] must be an object")
        name = _required_text(value, "name")
        if not _ID_PATTERN.fullmatch(name):
            raise DeploymentSpecError(f"{field}[{index}].name must use lower snake_case")
        shape = value.get("shape")
        if (
            not isinstance(shape, list)
            or not shape
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in shape)
        ):
            raise DeploymentSpecError(f"{field}[{index}].shape must contain fixed positive integers")
        dtype = _required_text(value, "dtype")
        if dtype != "float32":
            raise DeploymentSpecError(f"{field}[{index}].dtype must be float32 in deployment v1")
        parsed.append(TensorSpec(name=name, shape=tuple(shape), dtype=dtype))
    return tuple(parsed)


def load_deployment_spec(path: str | Path) -> DeploymentSpec:
    source_path = Path(path).resolve()
    try:
        raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DeploymentSpecError(f"unable to load deployment spec: {source_path}") from exc
    if not isinstance(raw, dict):
        raise DeploymentSpecError("deployment spec must be an object")

    spec_version = _required_text(raw, "spec_version")
    if spec_version != "1.0":
        raise DeploymentSpecError("spec_version must be 1.0")
    model_id = _required_text(raw, "model_id")
    registry_model_id = _required_text(raw, "registry_model_id")
    if not _ID_PATTERN.fullmatch(model_id) or not _ID_PATTERN.fullmatch(registry_model_id):
        raise DeploymentSpecError("model identifiers must use lower snake_case")
    digest = _required_text(raw, "sha256")
    if not _SHA256_PATTERN.fullmatch(digest):
        raise DeploymentSpecError("sha256 must contain 64 lowercase hexadecimal characters")
    opset = raw.get("opset_version")
    if isinstance(opset, bool) or not isinstance(opset, int) or opset <= 0:
        raise DeploymentSpecError("opset_version must be a positive integer")

    inputs = _parse_tensors(raw.get("inputs"), "inputs")
    outputs = _parse_tensors(raw.get("outputs"), "outputs")
    if len(inputs) != 1:
        raise DeploymentSpecError("deployment v1 supports exactly one input")
    if len(outputs) != 1:
        raise DeploymentSpecError("deployment v1 supports exactly one output")
    atc = raw.get("atc")
    if not isinstance(atc, dict):
        raise DeploymentSpecError("atc must be an object")
    input_format = _required_text(atc, "input_format")
    if input_format not in _INPUT_FORMATS:
        raise DeploymentSpecError(f"atc.input_format must be one of {sorted(_INPUT_FORMATS)}")
    framework = atc.get("framework")
    if framework != 5:
        raise DeploymentSpecError("atc.framework must be 5 for ONNX")
    if input_format == "NCHW" and len(inputs[0].shape) != 4:
        raise DeploymentSpecError("NCHW input must have rank 4")

    return DeploymentSpec(
        source_path=source_path,
        spec_version=spec_version,
        model_id=model_id,
        registry_model_id=registry_model_id,
        model_version=_required_text(raw, "model_version"),
        artifact_path=_portable_artifact_path(raw.get("artifact_path")),
        sha256=digest,
        opset_version=opset,
        inputs=inputs,
        outputs=outputs,
        input_format=input_format,
        framework=framework,
    )


def validate_registry_alignment(spec: DeploymentSpec, *, registry_path: str | Path) -> None:
    resource = load_model_registry(registry_path).get(spec.registry_model_id)
    mismatches: list[str] = []
    if resource.version != spec.model_version:
        mismatches.append("model_version")
    if resource.artifact_path != spec.artifact_path:
        mismatches.append("artifact_path")
    if resource.sha256 != spec.sha256:
        mismatches.append("sha256")
    if resource.backend != "onnxruntime_cpu":
        mismatches.append("backend")
    if mismatches:
        raise DeploymentSpecError(
            f"deployment spec does not match registry resource {spec.registry_model_id}: "
            + ", ".join(mismatches)
        )


def validate_model_artifact(spec: DeploymentSpec, *, repository_root: str | Path) -> str:
    model_path = Path(repository_root).resolve() / spec.artifact_path
    if not model_path.is_file():
        raise DeploymentSpecError(f"model file does not exist: {model_path}")
    digest = hashlib.sha256()
    with model_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != spec.sha256:
        raise DeploymentSpecError(
            f"model sha256 mismatch: expected {spec.sha256}, got {actual}"
        )
    return actual


def _portable_output_prefix(value: Path) -> str:
    text = value.as_posix()
    posix = PurePosixPath(text)
    windows = PureWindowsPath(text)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts:
        raise DeploymentSpecError("output_prefix must be repository-relative")
    if tuple(posix.parts[:2]) != ("artifacts", "models"):
        raise DeploymentSpecError("output_prefix must be under artifacts/models")
    return text


def build_atc_command(
    spec: DeploymentSpec,
    *,
    soc_version: str,
    output_prefix: Path,
    atc_binary: str = "atc",
) -> list[str]:
    if not _SOC_PATTERN.fullmatch(soc_version):
        raise DeploymentSpecError("soc_version contains unsupported characters")
    if not atc_binary or Path(atc_binary).name != atc_binary:
        raise DeploymentSpecError("atc_binary must be a command name without a path")
    input_spec = spec.inputs[0]
    input_shape = ",".join(str(value) for value in input_spec.shape)
    return [
        atc_binary,
        f"--model={spec.artifact_path.as_posix()}",
        f"--framework={spec.framework}",
        f"--output={_portable_output_prefix(output_prefix)}",
        f"--input_format={spec.input_format}",
        f"--input_shape={input_spec.name}:{input_shape}",
        f"--soc_version={soc_version}",
    ]


def _process_payload(process: subprocess.CompletedProcess[str]) -> dict[str, object]:
    return {
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
    }


def execute_conversion(
    spec: DeploymentSpec,
    *,
    repository_root: str | Path,
    output_prefix: Path,
    soc_version: str,
    cann_version: str,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    atc_binary: str = "atc",
) -> dict[str, object]:
    """Run ATC once and return evidence only for a newly generated OM artifact."""

    root = Path(repository_root).resolve()
    source_sha256 = validate_model_artifact(spec, repository_root=root)
    command = build_atc_command(
        spec,
        soc_version=soc_version,
        output_prefix=output_prefix,
        atc_binary=atc_binary,
    )
    portable_prefix = _portable_output_prefix(output_prefix)
    om_relative_path = Path(f"{portable_prefix}.om")
    om_path = root / om_relative_path
    if om_path.exists():
        raise DeploymentSpecError(f"refusing to overwrite existing OM artifact: {om_path}")
    om_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        help_process = run(
            [atc_binary, "--help"],
            cwd=root,
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
        conversion_process = run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        return {
            "status": "fail",
            "error": "atc_unavailable",
            "model_id": spec.model_id,
            "source_sha256": source_sha256,
            "soc_version": soc_version,
            "cann_version": cann_version,
            "command": command,
            "command_text": shlex.join(command),
            "executed": False,
            "atc_verified": False,
            "stderr": str(exc),
        }

    report: dict[str, object] = {
        "model_id": spec.model_id,
        "registry_model_id": spec.registry_model_id,
        "model_version": spec.model_version,
        "source_sha256": source_sha256,
        "opset_version": spec.opset_version,
        "soc_version": soc_version,
        "cann_version": cann_version,
        "command": command,
        "command_text": shlex.join(command),
        "executed": True,
        "atc_help": _process_payload(help_process),
        "returncode": conversion_process.returncode,
        "stdout": conversion_process.stdout,
        "stderr": conversion_process.stderr,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if conversion_process.returncode != 0:
        return report | {"status": "fail", "error": "atc_failed", "atc_verified": False}
    if not om_path.is_file():
        return report | {"status": "fail", "error": "atc_succeeded_without_om", "atc_verified": False}

    return report | {
        "status": "pass",
        "atc_verified": True,
        "om_path": om_relative_path.as_posix(),
        "om_sha256": _sha256_file(om_path),
        "om_size_bytes": om_path.stat().st_size,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_conversion_report(report: Mapping[str, object], path: str | Path) -> None:
    """Atomically write a standards-compliant conversion evidence document."""

    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = report_path.with_name(f".{report_path.name}.tmp")
    temporary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an ONNX handoff and prepare ATC conversion.")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--soc-version", required=True)
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--output-prefix")
    parser.add_argument("--report", required=True)
    parser.add_argument("--cann-version", default="not_recorded")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    repository_root = Path(args.repository_root).resolve()
    spec = load_deployment_spec(args.spec)
    validate_registry_alignment(
        spec,
        registry_path=repository_root / "configs" / "model_registry.yaml",
    )
    digest = validate_model_artifact(spec, repository_root=repository_root)
    output_prefix = Path(args.output_prefix) if args.output_prefix else Path(
        f"artifacts/models/deployment/{spec.model_id}/model"
    )
    command = build_atc_command(
        spec,
        soc_version=args.soc_version,
        output_prefix=output_prefix,
    )
    report: dict[str, object] = {
        "status": "prepared",
        "model_id": spec.model_id,
        "registry_model_id": spec.registry_model_id,
        "model_version": spec.model_version,
        "source_sha256": digest,
        "opset_version": spec.opset_version,
        "soc_version": args.soc_version,
        "cann_version": args.cann_version,
        "command": command,
        "command_text": shlex.join(command),
        "executed": False,
        "atc_verified": False,
    }
    if args.execute:
        report = execute_conversion(
            spec,
            repository_root=repository_root,
            output_prefix=output_prefix,
            soc_version=args.soc_version,
            cann_version=args.cann_version,
        )

    write_conversion_report(report, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    if report["status"] == "fail":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
