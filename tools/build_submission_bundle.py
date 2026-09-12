"""Build a verifiable, current XA-202601 competition-candidate bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

import yaml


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
SOURCE_EXCLUDED_PARTS = {".git", ".venv", ".worktrees", "artifacts", "runs", "__pycache__", ".pytest_cache"}
BANNED_SUFFIXES = {".mp4", ".avi", ".mov", ".om"}


class BundleError(RuntimeError):
    """Raised when bundle inputs or contents violate the submission policy."""


@dataclass(frozen=True)
class BundleResult:
    zip_path: Path
    sha256_path: Path
    manifest_path: Path
    file_count: int
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _relative_is_allowed(relative_path: Path) -> bool:
    return not any(part in SOURCE_EXCLUDED_PARTS for part in relative_path.parts)


def collect_tracked_files(repo_root: Path) -> list[Path]:
    """Return packageable tracked files, excluding local runtime state."""

    completed = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise BundleError(f"git ls-files failed for {repo_root}")
    tracked: list[Path] = []
    for raw_path in completed.stdout.split(b"\0"):
        if not raw_path:
            continue
        try:
            relative = Path(raw_path.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise BundleError("tracked path is not UTF-8") from exc
        source = repo_root / relative
        if source.is_file() and _relative_is_allowed(relative):
            tracked.append(relative)
    return sorted(tracked, key=lambda path: path.as_posix())


def _load_registry(path: Path) -> dict[str, dict[str, Any]]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise BundleError(f"unable to read model registry: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise BundleError("model registry must contain a models list")
    models: dict[str, dict[str, Any]] = {}
    for item in payload["models"]:
        if not isinstance(item, dict) or not isinstance(item.get("model_id"), str):
            raise BundleError("model registry contains an invalid model entry")
        models[item["model_id"]] = item
    missing = [model_id for model_id in FORMAL_MODEL_IDS if model_id not in models]
    if missing:
        raise BundleError(f"formal model registry is incomplete: {missing}")
    return models


def copy_formal_artifacts(repo_root: Path, artifact_root: Path, staging_root: Path) -> list[dict[str, str]]:
    """Copy and hash-verify the eight formal resources registered for runtime."""

    models = _load_registry(repo_root / "configs" / "model_registry.yaml")
    copied: list[dict[str, str]] = []
    for model_id in FORMAL_MODEL_IDS:
        model = models[model_id]
        artifact_value = model.get("artifact_path")
        expected_hash = model.get("sha256")
        if not isinstance(artifact_value, str) or not isinstance(expected_hash, str):
            raise BundleError(f"model {model_id} lacks artifact_path or sha256")
        relative = Path(artifact_value)
        if relative.is_absolute() or ".." in relative.parts:
            raise BundleError(f"model {model_id} has unsafe artifact path")
        source = artifact_root / relative
        if not source.is_file():
            raise BundleError(f"formal artifact is missing: {source}")
        actual_hash = _sha256(source)
        if actual_hash.lower() != expected_hash.lower():
            raise BundleError(f"formal artifact SHA256 mismatch for {model_id}")
        _copy_file(source, staging_root / relative)
        copied.append(
            {
                "model_id": model_id,
                "backend": str(model.get("backend", "unknown")),
                "artifact_path": relative.as_posix(),
                "sha256": actual_hash,
            }
        )
    return copied


def _load_incremental_evidence(repo_root: Path) -> tuple[str, dict[str, Any]]:
    path = repo_root / "docs" / "metrics" / "incremental_round_1_gpu_handoff.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"unable to read incremental evidence: {path}") from exc
    retrained = payload.get("retrained_candidate")
    if not isinstance(retrained, dict):
        raise BundleError("incremental evidence lacks retrained_candidate")
    bundle = retrained.get("bundle")
    saturation = retrained.get("saturation_gate")
    promotion = retrained.get("promotion")
    official = payload.get("official_metrics")
    if not isinstance(bundle, dict) or not isinstance(bundle.get("bundle_id"), str):
        raise BundleError("incremental evidence lacks retrained bundle_id")
    if not isinstance(saturation, dict) or saturation.get("status") != "passed":
        raise BundleError("retrained incremental candidate has not passed saturation gate")
    if not isinstance(promotion, dict) or promotion.get("promoted") is not False:
        raise BundleError("incremental candidate must remain unpromoted")
    if not isinstance(official, dict) or official.get("status") != "not_measured":
        raise BundleError("incremental official metrics status must remain not_measured")
    return bundle["bundle_id"], payload


def copy_retrained_incremental_candidate(repo_root: Path, artifact_root: Path, staging_root: Path) -> dict[str, Any]:
    """Copy only the retrained candidate that passed the saturation diagnostic."""

    bundle_id, evidence = _load_incremental_evidence(repo_root)
    source = artifact_root / "artifacts" / "imported_gpu_runs" / "incremental_round_1" / bundle_id
    destination = staging_root / "candidates" / "incremental_round_1"
    required = (source / "handoff_manifest.json", source / "verification_report.json")
    for required_path in required:
        if not required_path.is_file():
            raise BundleError(f"missing incremental handoff file: {required_path}")
        _copy_file(required_path, destination / required_path.name)
    for sensor in ("ir", "sar"):
        sensor_source = source / "payload" / sensor
        if not sensor_source.is_dir():
            raise BundleError(f"missing incremental {sensor} payload: {sensor_source}")
        for file_path in sorted(sensor_source.rglob("*")):
            if file_path.is_file():
                _copy_file(file_path, destination / "payload" / sensor / file_path.relative_to(sensor_source))
    return {
        "bundle_id": bundle_id,
        "status": "unpromoted_waiting_for_official_evaluation",
        "official_metrics": evidence["official_metrics"],
    }


def copy_smoke_inputs(artifact_root: Path, staging_root: Path) -> list[dict[str, str]]:
    """Copy one deterministic, unlabeled IR and SAR input for package-local smoke tests."""

    source_root = artifact_root / "artifacts" / "yolo_dataset" / "images" / "test"
    if not source_root.is_dir():
        raise BundleError(f"missing frozen test image directory: {source_root}")
    selected: list[dict[str, str]] = []
    for sensor, output_name in (("ir", "ir_smoke.png"), ("sar", "sar_smoke.png")):
        candidates = sorted(source_root.glob(f"{sensor}_*.png"))
        if not candidates:
            raise BundleError(f"no {sensor.upper()} PNG smoke input found in {source_root}")
        source = candidates[0]
        destination = staging_root / "examples" / "inputs" / output_name
        _copy_file(source, destination)
        selected.append({"sensor": sensor.upper(), "path": destination.relative_to(staging_root).as_posix()})
    return selected


def _git_head(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise BundleError(f"git rev-parse HEAD failed for {repo_root}")
    return completed.stdout.strip()


def _write_package_docs(
    staging_root: Path,
    *,
    build_date: str,
    source_commit: str,
    formal_models: list[dict[str, str]],
    incremental: dict[str, Any],
    smoke_inputs: list[dict[str, str]],
) -> None:
    manifest = {
        "schema_version": "xa_submission_bundle_v1",
        "bundle_status": "current_candidate_not_final_310b_submission",
        "build_date": build_date,
        "source_commit": source_commit,
        "video_included": False,
        "formal_models": formal_models,
        "incremental_candidate": incremental,
        "smoke_inputs": smoke_inputs,
        "external_blockers": {
            "official_incremental_metrics": "not_measured",
            "ascend_310b_validation": "verified_external_evidence_not_embedded",
            "competition_submission_bundle": "current_candidate_only",
        },
        "excluded": [
            "full_raw_datasets",
            "full_yolo_dataset",
            "labels_for_smoke_inputs",
            "videos",
            "om_artifacts",
            "acl_runtime_outputs",
            "git_history",
            "virtual_environment",
            "initial_rejected_incremental_candidate",
        ],
    }
    (staging_root / "PACKAGE_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    readme = """# XA-202601 当前参赛候选包

本包是截至当前源码与本机正式资源生成的阶段性参赛候选包，按要求未包含演示视频。

## 已包含

- 可追踪源码、配置、测试、接口契约、数据说明、冻结指标和总体方案报告；
- scene_v1、decision_v1、det_ir_v1、det_sar_v1 的 PyTorch/ONNX 正式资源；
- 通过饱和门禁的 IR/SAR Incremental Round 1 重训候选；
- 一张 IR 与一张 SAR 无标签 smoke 图像；
- PACKAGE_MANIFEST.json 与 SHA256SUMS.txt。

## 当前边界

- 官方增量 New-mAP50/KRR 尚未测量，增量候选未晋级、未登记、未接入正式 Pipeline；
- Ascend310B4 的匿名 AUTO 路由、全流程结果写出和 10 warmup + 30 measured 的设备技术验证已完成；为保持候选包可移植性，本包不嵌入 OM、ACL 日志或私有板端运行时；
- 未包含完整原始数据、完整 YOLO 数据集、示例图标签、演示视频、Git 历史或 Python 虚拟环境。

## 解压后的验证

先在具备项目依赖的 Python 环境安装依赖：

```powershell
python -m pip install -r requirements.txt
python -m tools.check_project_readiness --repo-root . --artifact-root .
python -m tools.run_formal_pipeline --image examples/inputs/ir_smoke.png --sensor IR --runtime onnx
python -m tools.run_formal_pipeline --image examples/inputs/sar_smoke.png --sensor SAR --runtime onnx
```

readiness 成功应只报告两项外部阻塞；两条 smoke 命令都应输出 `fallback_used=false`。
"""
    (staging_root / "参赛包说明.md").write_text(readme, encoding="utf-8")


def _regular_files(root: Path) -> list[Path]:
    return sorted((path for path in root.rglob("*") if path.is_file()), key=lambda path: path.relative_to(root).as_posix())


def _write_checksums(staging_root: Path) -> None:
    lines = []
    for path in _regular_files(staging_root):
        relative = path.relative_to(staging_root).as_posix()
        if relative == "SHA256SUMS.txt":
            continue
        lines.append(f"{_sha256(path)}  {path.stat().st_size}  {relative}")
    (staging_root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _zip_directory(staging_parent: Path, staging_root: Path, zip_path: Path, build_date: str) -> None:
    try:
        timestamp = datetime.strptime(build_date, "%Y%m%d")
    except ValueError as exc:
        raise BundleError("build_date must use YYYYMMDD") from exc
    zip_time = (timestamp.year, timestamp.month, timestamp.day, 0, 0, 0)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in _regular_files(staging_parent):
            relative = path.relative_to(staging_parent).as_posix()
            info = zipfile.ZipInfo(relative, date_time=zip_time)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())


def _validate_member_name(name: str, root_name: str) -> None:
    member = PurePosixPath(name)
    if member.is_absolute() or ".." in member.parts or not member.parts or member.parts[0] != root_name:
        raise BundleError(f"unsafe or unexpected ZIP member: {name}")


def _parse_checksum_lines(payload: str) -> dict[str, tuple[str, int]]:
    checksums: dict[str, tuple[str, int]] = {}
    for line in payload.splitlines():
        parts = line.split("  ", 2)
        if len(parts) != 3:
            raise BundleError("invalid SHA256SUMS line")
        digest, size, relative = parts
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise BundleError("invalid SHA256SUMS digest")
        try:
            parsed_size = int(size)
        except ValueError as exc:
            raise BundleError("invalid SHA256SUMS size") from exc
        checksums[relative] = (digest, parsed_size)
    return checksums


def validate_bundle(zip_path: Path) -> dict[str, Any]:
    """Validate package structure, policy metadata and every listed file hash."""

    if not zip_path.is_file():
        raise BundleError(f"bundle does not exist: {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise BundleError(f"corrupt ZIP member: {bad_member}")
        members = [item for item in archive.infolist() if not item.is_dir()]
        if not members:
            raise BundleError("bundle has no files")
        root_parts = {PurePosixPath(item.filename).parts[0] for item in members if PurePosixPath(item.filename).parts}
        if len(root_parts) != 1:
            raise BundleError("bundle must have exactly one top-level directory")
        root_name = next(iter(root_parts))
        for item in members:
            _validate_member_name(item.filename, root_name)
            relative = PurePosixPath(item.filename).relative_to(root_name)
            if relative.suffix.lower() in BANNED_SUFFIXES:
                raise BundleError(f"banned file suffix in bundle: {relative}")
            if any(part in {".git", ".venv", ".worktrees", "runs", "__pycache__", ".pytest_cache"} for part in relative.parts):
                raise BundleError(f"banned path in bundle: {relative}")
            if relative.parts[:2] == ("artifacts", "yolo_dataset"):
                raise BundleError("full YOLO dataset must not be bundled")

        manifest_name = f"{root_name}/PACKAGE_MANIFEST.json"
        sums_name = f"{root_name}/SHA256SUMS.txt"
        try:
            manifest = json.loads(archive.read(manifest_name).decode("utf-8"))
            checksums = _parse_checksum_lines(archive.read(sums_name).decode("utf-8"))
        except KeyError as exc:
            raise BundleError("bundle lacks required package metadata") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError("bundle package metadata is invalid") from exc

        if manifest.get("video_included") is not False:
            raise BundleError("bundle must declare video_included=false")
        blockers = manifest.get("external_blockers")
        if not isinstance(blockers, dict):
            raise BundleError("bundle external blockers are invalid")
        if blockers.get("official_incremental_metrics") != "not_measured":
            raise BundleError("bundle must retain not_measured incremental metrics")
        if blockers.get("ascend_310b_validation") != "verified_external_evidence_not_embedded":
            raise BundleError("bundle must record verified-but-not-embedded Ascend validation")

        expected_paths = {
            PurePosixPath(item.filename).relative_to(root_name).as_posix()
            for item in members
            if item.filename != sums_name
        }
        if set(checksums) != expected_paths:
            raise BundleError("SHA256SUMS does not cover exactly the package files")
        for relative, (expected_hash, expected_size) in checksums.items():
            payload = archive.read(f"{root_name}/{relative}")
            actual_hash = hashlib.sha256(payload).hexdigest()
            if actual_hash != expected_hash or len(payload) != expected_size:
                raise BundleError(f"SHA256 mismatch for {relative}")

    return {
        "root_name": root_name,
        "file_count": len(members),
        "video_included": False,
        "official_incremental_metrics": blockers["official_incremental_metrics"],
        "ascend_310b_validation": blockers["ascend_310b_validation"],
    }


def _run_json_command(command: Sequence[str], cwd: Path) -> dict[str, Any]:
    completed = subprocess.run(command, cwd=cwd, check=False, capture_output=True, text=True, encoding="utf-8")
    if completed.returncode != 0:
        raise BundleError(f"package runtime command failed: {' '.join(command)}\n{completed.stderr or completed.stdout}")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise BundleError(f"package runtime command returned invalid JSON: {' '.join(command)}") from exc


def formal_resource_statuses(resources: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the package's required formal resources in their declared order."""

    by_model_id = {
        item.get("model_id"): item
        for item in resources
        if isinstance(item.get("model_id"), str)
    }
    return [
        by_model_id.get(model_id, {"model_id": model_id, "status": "missing"})
        for model_id in FORMAL_MODEL_IDS
    ]


def validate_runtime(zip_path: Path) -> dict[str, Any]:
    """Run readiness plus both CPU ONNX smokes from a fresh ZIP extraction."""

    validation = validate_bundle(zip_path)
    with tempfile.TemporaryDirectory(prefix="xa_submission_extract_") as temp_directory:
        destination = Path(temp_directory)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(destination)
        package_root = destination / validation["root_name"]
        readiness = _run_json_command(
            [sys.executable, "-m", "tools.check_project_readiness", "--repo-root", ".", "--artifact-root", "."],
            package_root,
        )
        if readiness.get("status") != "ready_except_external_blockers":
            raise BundleError("extracted package readiness did not pass")
        resources = readiness.get("local_prerequisites", {}).get("resources", [])
        if not isinstance(resources, list):
            raise BundleError("extracted package formal resources are invalid")
        formal_resources = formal_resource_statuses(resources)
        if any(item.get("status") != "present" for item in formal_resources):
            raise BundleError("extracted package formal resources are incomplete")
        smokes: dict[str, dict[str, Any]] = {}
        for sensor, filename in (("IR", "ir_smoke.png"), ("SAR", "sar_smoke.png")):
            output = _run_json_command(
                [
                    sys.executable,
                    "-m",
                    "tools.run_formal_pipeline",
                    "--image",
                    f"examples/inputs/{filename}",
                    "--sensor",
                    sensor,
                    "--runtime",
                    "onnx",
                ],
                package_root,
            )
            if output.get("fallback_used") is not False:
                raise BundleError(f"{sensor} extracted package smoke used fallback")
            if output.get("requested_detector_id") != output.get("resolved_detector_id"):
                raise BundleError(f"{sensor} extracted package route did not resolve requested detector")
            smokes[sensor] = {
                "requested_detector_id": output["requested_detector_id"],
                "resolved_detector_id": output["resolved_detector_id"],
                "fallback_used": output["fallback_used"],
            }
    return {"readiness": readiness["status"], "smokes": smokes}


def build_bundle(
    *,
    repo_root: Path,
    artifact_root: Path,
    output_dir: Path,
    build_date: str,
    verify_runtime: bool = False,
    overwrite: bool = False,
) -> BundleResult:
    """Build a current candidate bundle from tracked code and verified local artifacts."""

    repo_root = repo_root.resolve()
    artifact_root = artifact_root.resolve()
    output_dir = output_dir.resolve()
    if not repo_root.is_dir() or not artifact_root.is_dir():
        raise BundleError("repo_root and artifact_root must both exist")
    try:
        datetime.strptime(build_date, "%Y%m%d")
    except ValueError as exc:
        raise BundleError("build_date must use YYYYMMDD") from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = f"XA-202601_submission_bundle_{build_date}"
    zip_path = output_dir / f"{bundle_name}.zip"
    sha256_path = output_dir / f"{bundle_name}.zip.sha256.txt"
    manifest_path = output_dir / f"{bundle_name}.manifest.json"
    if not overwrite and any(path.exists() for path in (zip_path, sha256_path, manifest_path)):
        raise BundleError(f"bundle output already exists: {zip_path}")

    with tempfile.TemporaryDirectory(prefix="xa_submission_stage_", dir=output_dir) as temp_directory:
        staging_parent = Path(temp_directory)
        staging_root = staging_parent / bundle_name
        staging_root.mkdir()
        for relative in collect_tracked_files(repo_root):
            _copy_file(repo_root / relative, staging_root / relative)
        formal_models = copy_formal_artifacts(repo_root, artifact_root, staging_root)
        incremental = copy_retrained_incremental_candidate(repo_root, artifact_root, staging_root)
        smoke_inputs = copy_smoke_inputs(artifact_root, staging_root)
        _write_package_docs(
            staging_root,
            build_date=build_date,
            source_commit=_git_head(repo_root),
            formal_models=formal_models,
            incremental=incremental,
            smoke_inputs=smoke_inputs,
        )
        _write_checksums(staging_root)
        _zip_directory(staging_parent, staging_root, zip_path, build_date)

    validation = validate_bundle(zip_path)
    package_hash = _sha256(zip_path)
    sha256_path.write_text(f"{package_hash}  {zip_path.name}\n", encoding="utf-8")
    manifest_path.write_text(
        json.dumps(
            {
                "zip_path": zip_path.name,
                "zip_sha256": package_hash,
                "file_count": validation["file_count"],
                "bundle_validation": validation,
                "runtime_validation": validate_runtime(zip_path) if verify_runtime else None,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return BundleResult(
        zip_path=zip_path,
        sha256_path=sha256_path,
        manifest_path=manifest_path,
        file_count=validation["file_count"],
        sha256=package_hash,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the current XA-202601 competition candidate bundle.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-date", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--verify-runtime", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = build_bundle(
            repo_root=args.repo_root,
            artifact_root=args.artifact_root,
            output_dir=args.output_dir,
            build_date=args.build_date,
            verify_runtime=args.verify_runtime,
            overwrite=args.overwrite,
        )
    except BundleError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "zip_path": str(result.zip_path),
                "sha256_path": str(result.sha256_path),
                "manifest_path": str(result.manifest_path),
                "file_count": result.file_count,
                "sha256": result.sha256,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
