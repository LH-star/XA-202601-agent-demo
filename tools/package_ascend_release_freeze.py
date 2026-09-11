"""Package a read-only Ascend310B4 release verifier without model payloads."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Sequence
import zipfile


_EXPECTED_EVIDENCE_SCHEMA = "xa_ascend310b4_auto_v8"
_EXPECTED_EVIDENCE_STATUS = "candidate_auto_pipeline_verified"
_EXPECTED_MODEL_IDS = (
    "sensor_v1",
    "scene_v1",
    "decision_v1",
    "det_ir_v1",
    "det_sar_v1",
    "det_ir_opt_v1_inc_r2_round_1_candidate",
    "det_sar_opt_v1_inc_r2_round_1_candidate",
)
_CANDIDATE_STATUS = "unpromoted_pending_official_new_map50_and_krr"
_ARCHIVE_NAME = "ascend310b4-release-freeze-v1.zip"
_MANIFEST_NAME = "ascend_release_v1.json"
_VERIFIER_NAME = "verify_ascend_release.py"


class ReleasePackageError(ValueError):
    """Raised when a release declaration cannot be safely frozen."""


@dataclass(frozen=True, slots=True)
class ReleaseModel:
    model_id: str
    path: str
    sha256: str
    version: str


@dataclass(frozen=True, slots=True)
class ReleasePackage:
    archive_path: Path
    sha256_path: Path
    manifest_path: Path
    verifier_path: Path
    sha256: str


_VERIFIER_SOURCE = r'''#!/usr/bin/env python3
"""Verify a frozen Ascend310B4 release without changing board files."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import subprocess
import sys


def _dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment(manifest, skip):
    if skip:
        return {"status": "skipped", "checks": []}
    checks = []

    architecture = platform.machine()
    checks.append({"name": "architecture", "expected": "aarch64", "actual": architecture,
                   "status": "matched" if architecture == "aarch64" else "failed"})

    cann_root = Path(manifest["cann_root"])
    checks.append({"name": "cann_root", "path": str(cann_root),
                   "status": "matched" if cann_root.is_dir() else "failed"})

    try:
        npu = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=False)
        output = f"{npu.stdout}\n{npu.stderr}".lower()
        npu_ok = npu.returncode == 0 and "310b4" in output and "ok" in output
        checks.append({"name": "npu_smi", "status": "matched" if npu_ok else "failed"})
    except OSError as exc:
        checks.append({"name": "npu_smi", "status": "failed", "reason": str(exc)})

    try:
        acl = importlib.import_module("acl")
        checks.append({"name": "acl_import", "path": str(getattr(acl, "__file__", "")), "status": "matched"})
    except Exception as exc:  # Board environment must report rather than crash.
        checks.append({"name": "acl_import", "status": "failed", "reason": str(exc)})

    return {"status": "pass" if all(item["status"] == "matched" for item in checks) else "fail", "checks": checks}


def verify(manifest, skip_environment):
    environment = _environment(manifest, skip_environment)
    runtime_path = Path(manifest["runtime_dir"])
    runtime = {"path": str(runtime_path), "status": "present" if runtime_path.is_dir() else "missing"}
    models = []
    for model in manifest["models"]:
        path = Path(model["path"])
        if not path.is_file():
            status = "missing"
            actual = None
        else:
            actual = _hash_file(path)
            status = "matched" if actual == model["sha256"] else "sha256_mismatch"
        entry = {"model_id": model["model_id"], "path": str(path), "status": status}
        if actual is not None:
            entry["actual_sha256"] = actual
        models.append(entry)
    environment_ok = environment["status"] in {"pass", "skipped"}
    success = environment_ok and runtime["status"] == "present" and all(item["status"] == "matched" for item in models)
    return {
        "schema_version": manifest["schema_version"],
        "status": "pass" if success else "fail",
        "candidate_status": manifest["candidate_status"],
        "environment": environment,
        "runtime": runtime,
        "models": models,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-environment", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != "xa_ascend_release_v1":
            raise ValueError("unsupported release manifest schema_version")
        report = verify(manifest, args.skip_environment)
    except (KeyError, OSError, TypeError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        report = {"schema_version": "xa_ascend_release_v1", "status": "fail", "error": str(exc)}
    encoded = _dump(report) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _non_empty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReleasePackageError(f"{field} must be a non-empty string")
    return value.strip()


def _absolute_posix_path(value: object, field: str) -> str:
    path = _non_empty_string(value, field)
    if not PurePosixPath(path).is_absolute() or "\\" in path:
        raise ReleasePackageError(f"{field} must be an absolute POSIX path")
    return path


def _sha256_text(value: object, field: str) -> str:
    digest = _non_empty_string(value, field)
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ReleasePackageError(f"{field} must be a lowercase SHA256 digest")
    return digest


def _read_evidence(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReleasePackageError(f"unable to read Ascend AUTO evidence: {path}") from exc
    if not isinstance(payload, dict):
        raise ReleasePackageError("Ascend AUTO evidence must be a JSON object")
    if payload.get("schema_version") != _EXPECTED_EVIDENCE_SCHEMA:
        raise ReleasePackageError("Ascend AUTO evidence schema_version is unsupported")
    if payload.get("status") != _EXPECTED_EVIDENCE_STATUS:
        raise ReleasePackageError("Ascend AUTO evidence is not a verified candidate pipeline")
    candidate = payload.get("candidate")
    if not isinstance(candidate, dict) or candidate.get("status") != _CANDIDATE_STATUS:
        raise ReleasePackageError("Ascend AUTO evidence must retain the unpromoted incremental candidate")
    return payload


def _validate_models(models: Sequence[ReleaseModel]) -> tuple[ReleaseModel, ...]:
    frozen = tuple(models)
    if len(frozen) != len(_EXPECTED_MODEL_IDS):
        raise ReleasePackageError("release must declare exactly five board models")
    identifiers = tuple(_non_empty_string(model.model_id, "model_id") for model in frozen)
    if identifiers != _EXPECTED_MODEL_IDS:
        raise ReleasePackageError(f"models must be declared in frozen order: {list(_EXPECTED_MODEL_IDS)}")
    for model in frozen:
        _absolute_posix_path(model.path, f"{model.model_id}.path")
        _sha256_text(model.sha256, f"{model.model_id}.sha256")
        _non_empty_string(model.version, f"{model.model_id}.version")
    return frozen


def _manifest(
    evidence: dict[str, object],
    *,
    runtime_dir: str,
    cann_root: str,
    models: tuple[ReleaseModel, ...],
    source_revision: str,
) -> dict[str, object]:
    return {
        "schema_version": "xa_ascend_release_v1",
        "source_revision": _non_empty_string(source_revision, "source_revision"),
        "evidence_schema_version": evidence["schema_version"],
        "evidence_status": evidence["status"],
        "candidate_status": _CANDIDATE_STATUS,
        "runtime_dir": _absolute_posix_path(runtime_dir, "runtime_dir"),
        "cann_root": _absolute_posix_path(cann_root, "cann_root"),
        "models": [
            {
                "model_id": model.model_id,
                "path": model.path,
                "sha256": model.sha256,
                "version": model.version,
            }
            for model in models
        ],
    }


def _prepare_output(output_dir: Path, *, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    owned = (
        output_dir / _ARCHIVE_NAME,
        output_dir / f"{_ARCHIVE_NAME}.sha256.txt",
        output_dir / _MANIFEST_NAME,
        output_dir / _VERIFIER_NAME,
    )
    unrelated = [path for path in output_dir.iterdir() if path not in owned]
    existing = [path for path in owned if path.exists()]
    if unrelated or (existing and not overwrite):
        raise ReleasePackageError("output directory is non-empty; use --overwrite only for an existing release package")
    if overwrite:
        for path in existing:
            path.unlink()


def build_release_package(
    *,
    evidence_path: Path,
    output_dir: Path,
    runtime_dir: str,
    cann_root: str,
    models: Sequence[ReleaseModel],
    source_revision: str,
    overwrite: bool = False,
) -> ReleasePackage:
    """Build a deterministic release package without opening declared model files."""

    evidence = _read_evidence(evidence_path)
    frozen_models = _validate_models(models)
    manifest = _manifest(
        evidence,
        runtime_dir=runtime_dir,
        cann_root=cann_root,
        models=frozen_models,
        source_revision=source_revision,
    )
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    verifier_bytes = _VERIFIER_SOURCE.replace("\r\n", "\n").encode("utf-8")
    _prepare_output(output_dir, overwrite=overwrite)

    manifest_path = output_dir / _MANIFEST_NAME
    verifier_path = output_dir / _VERIFIER_NAME
    archive_path = output_dir / _ARCHIVE_NAME
    sha256_path = output_dir / f"{_ARCHIVE_NAME}.sha256.txt"
    manifest_path.write_bytes(manifest_bytes)
    verifier_path.write_bytes(verifier_bytes)
    entries = {_MANIFEST_NAME: manifest_bytes, _VERIFIER_NAME: verifier_bytes}
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, entries[name])
    digest = _sha256_file(archive_path)
    sha256_path.write_text(f"{digest}  {archive_path.name}\n", encoding="ascii")
    return ReleasePackage(archive_path, sha256_path, manifest_path, verifier_path, digest)


def _default_source_revision() -> str:
    try:
        completed = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "not_available"
    return completed.stdout.strip() or "not_available"


def _parse_model(value: str) -> ReleaseModel:
    fields = value.split("|")
    if len(fields) != 4:
        raise ReleasePackageError("--model must be MODEL_ID|/absolute/path.om|sha256|version")
    return ReleaseModel(*fields)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path("docs/metrics/ascend_auto_v8_optimized_base_run2.json"),
    )
    parser.add_argument("--runtime-dir", required=True)
    parser.add_argument("--cann-root", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--source-revision", default=_default_source_revision())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_release_package(
            evidence_path=args.evidence,
            output_dir=args.output,
            runtime_dir=args.runtime_dir,
            cann_root=args.cann_root,
            models=tuple(_parse_model(item) for item in args.model),
            source_revision=args.source_revision,
            overwrite=args.overwrite,
        )
    except (ReleasePackageError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, allow_nan=False))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "archive": str(result.archive_path),
                "sha256_path": str(result.sha256_path),
                "manifest": str(result.manifest_path),
                "verifier": str(result.verifier_path),
                "sha256": result.sha256,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
