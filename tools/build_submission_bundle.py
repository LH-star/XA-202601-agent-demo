"""Build a verifiable, current XA-202601 competition-candidate bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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

from deployment.acceptance import (
    AcceptanceError,
    AcceptanceProfile,
    load_acceptance_profile,
    validate_acceptance_profile,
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
SOURCE_EXCLUDED_PARTS = {".git", ".venv", ".worktrees", "artifacts", "runs", "__pycache__", ".pytest_cache"}
BANNED_SUFFIXES = {".mp4", ".avi", ".mov", ".om"}
FINAL_RESULT_DIRECTORIES = {
    "base_model_base_test": "基础模型-基础测试集推理结果",
    "incremental_model_base_test": "增量模型-基础测试集推理结果",
    "incremental_model_incremental_test": "增量模型-增量测试集推理结果",
}
FINAL_MATERIAL_DESTINATIONS = {
    "registration_form": "参赛报名表",
    "overall_design_report": "总体方案设计报告",
    "technical_presentation": "技术方案PPT",
    "execution_guide": "全部软件程序源代码及说明/运行说明",
    "demo_video": "硬件端运行演示视频",
    "dataset_description": "数据集说明",
}
FINAL_FPS_DESTINATIONS = {
    "benchmark_report": "benchmark.json",
    "run_log": "run.txt",
    "monitor_log": "monitor.txt",
    "board_info": "board.txt",
}
FINAL_OM_MODEL_IDS = (
    "sensor_v1",
    "scene_v1",
    "decision_v1",
    "det_ir_base",
    "det_sar_base",
    "det_ir_incremental",
    "det_sar_incremental",
)
FINAL_IDENTITY_FIELDS = ("entry_id", "organization", "contact_name", "work_name", "phone", "fps_label")
FINAL_INPUT_SECTIONS = {
    "schema_version",
    "acceptance_profile",
    "identity",
    "materials",
    "fps_evidence",
    "results",
    "om_models",
}
_PLACEHOLDER_VALUES = {"tbd", "todo", "unknown", "待填写", "待确认", "未知", "xxx", "xx"}
_WINDOWS_FILENAME_FORBIDDEN = re.compile(r'[<>:"/\\|?*]')
_FINAL_PACKAGE_PROFILE_STATUSES = frozenset(
    {"submission_ready_pending_official_scoring", "candidate_ready_for_final_freeze"}
)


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


def _require_clean_git_checkout(repo_root: Path) -> None:
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise BundleError(f"git status failed for {repo_root}")
    if completed.stdout.strip():
        raise BundleError("final submission source checkout must be clean")


def _load_final_inputs(path: Path) -> tuple[dict[str, Any], Path]:
    manifest_path = path.resolve()
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"unable to read final inputs manifest: {manifest_path}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != "xa_final_submission_inputs_v1":
        raise BundleError("final inputs manifest must use schema_version xa_final_submission_inputs_v1")
    extra = sorted(set(payload) - FINAL_INPUT_SECTIONS)
    if extra:
        raise BundleError(f"final inputs manifest contains unsupported top-level entries: {', '.join(extra)}")
    return payload, manifest_path.parent


def _require_exact_mapping(payload: Any, *, field: str, required: Iterable[str]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise BundleError(f"{field} must be an object")
    required_set = set(required)
    missing = sorted(required_set - set(payload))
    extra = sorted(set(payload) - required_set)
    if missing:
        raise BundleError(f"{field} is missing required entries: {', '.join(missing)}")
    if extra:
        raise BundleError(f"{field} contains unsupported entries: {', '.join(extra)}")
    return payload


def _validated_identity(payload: Any) -> dict[str, str]:
    identity = _require_exact_mapping(payload, field="identity", required=FINAL_IDENTITY_FIELDS)
    normalized: dict[str, str] = {}
    for field in FINAL_IDENTITY_FIELDS:
        value = identity[field]
        if not isinstance(value, str) or not value.strip():
            raise BundleError(f"identity.{field} must be a non-empty string")
        value = value.strip()
        if value.casefold() in _PLACEHOLDER_VALUES or "待填" in value or "待确认" in value:
            raise BundleError(f"identity.{field} must not contain a placeholder")
        if _WINDOWS_FILENAME_FORBIDDEN.search(value) or value.endswith((".", " ")):
            raise BundleError(f"identity.{field} contains characters unsafe for the final archive name")
        normalized[field] = value
    if not re.fullmatch(r"[0-9+ -]{6,20}", normalized["phone"]):
        raise BundleError("identity.phone must be a real telephone number")
    try:
        fps_value = float(normalized["fps_label"])
    except ValueError as exc:
        raise BundleError("identity.fps_label must be numeric") from exc
    if not math.isfinite(fps_value) or fps_value <= 0.0:
        raise BundleError("identity.fps_label must be positive and finite")
    return normalized


def _resolve_input_file(base: Path, value: Any, *, field: str, suffixes: set[str] | None = None) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise BundleError(f"{field} must name a file")
    raw = Path(value)
    path = (raw if raw.is_absolute() else base / raw).resolve()
    if not path.is_file() or path.is_symlink():
        raise BundleError(f"{field} file does not exist or is not a regular file: {path}")
    if path.stat().st_size == 0:
        raise BundleError(f"{field} must not be empty: {path}")
    if suffixes is not None and path.suffix.lower() not in suffixes:
        raise BundleError(f"{field} has unsupported file type: {path.suffix}")
    return path


def _resolve_input_directory(base: Path, value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise BundleError(f"{field} must name a directory")
    raw = Path(value)
    path = (raw if raw.is_absolute() else base / raw).resolve()
    if not path.is_dir() or path.is_symlink():
        raise BundleError(f"{field} directory does not exist: {path}")
    return path


def _validate_prediction_directory(path: Path, *, field: str) -> tuple[Path, ...]:
    all_files = tuple(item for item in path.rglob("*") if item.is_file() or item.is_symlink())
    if any(item.parent != path or item.suffix.lower() != ".txt" or item.is_symlink() for item in all_files):
        raise BundleError(f"{field} must contain only flat .txt prediction files")
    files = tuple(sorted(all_files, key=lambda item: item.name))
    if not files:
        raise BundleError(f"{field} contains no prediction .txt files")
    for file_path in files:
        for line_number, raw_line in enumerate(file_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not raw_line.strip():
                continue
            columns = raw_line.split()
            if len(columns) != 6:
                raise BundleError(f"{field}/{file_path.name}:{line_number} must contain six columns")
            try:
                label = int(columns[0])
                values = [float(value) for value in columns[1:]]
            except ValueError as exc:
                raise BundleError(f"{field}/{file_path.name}:{line_number} contains a non-numeric value") from exc
            x, y, width, height, confidence = values
            if label not in range(6):
                raise BundleError(f"{field}/{file_path.name}:{line_number} has a class outside 0..5")
            if not all(math.isfinite(value) for value in values):
                raise BundleError(f"{field}/{file_path.name}:{line_number} contains a non-finite value")
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < width <= 1.0 and 0.0 < height <= 1.0):
                raise BundleError(f"{field}/{file_path.name}:{line_number} has an invalid normalized box")
            if not 0.0 <= confidence <= 1.0:
                raise BundleError(f"{field}/{file_path.name}:{line_number} has an invalid confidence")
    return files


def _validate_fps_report(path: Path, *, fps_label: str) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BundleError("fps_evidence.benchmark_report must be valid JSON") from exc
    if not isinstance(report, dict) or report.get("backend") != "ascend310b4_acl":
        raise BundleError("FPS benchmark must come from the ascend310b4_acl backend")
    required_stages = {"image_decode", "pipeline", "yolo_result_write"}
    included_stages = report.get("included_stages")
    if (
        report.get("competition_fps_eligible") is not True
        or report.get("measurement_scope") != "full_disk_to_result_file"
        or not isinstance(included_stages, list)
        or not required_stages.issubset(included_stages)
    ):
        raise BundleError("FPS benchmark must use the full disk-to-result competition scope")
    try:
        frames = int(report["processed_frames"])
        elapsed_ms = float(report["total_elapsed_ms"])
        fps = float(report["end_to_end_fps"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BundleError("FPS benchmark lacks numeric processed_frames, total_elapsed_ms or end_to_end_fps") from exc
    if frames <= 0 or elapsed_ms <= 0.0 or not math.isfinite(fps) or fps <= 0.0:
        raise BundleError("FPS benchmark values must be positive and finite")
    calculated = 1000.0 * frames / elapsed_ms
    if not math.isclose(fps, calculated, rel_tol=1e-6, abs_tol=1e-6):
        raise BundleError("FPS benchmark does not equal processed_frames / total_elapsed")
    if not math.isclose(float(fps_label), round(fps, 2), abs_tol=0.005):
        raise BundleError("identity.fps_label does not match the benchmark rounded to two decimals")
    return report


def _load_final_acceptance_profile(manifest_base: Path, value: Any) -> tuple[AcceptanceProfile, Path]:
    path = _resolve_input_file(
        manifest_base,
        value,
        field="acceptance_profile",
        suffixes={".yaml", ".yml"},
    )
    try:
        profile = load_acceptance_profile(path)
        validate_acceptance_profile(profile, require_submission_ready=True)
    except AcceptanceError as exc:
        raise BundleError(f"acceptance_profile is not ready for final submission: {exc}") from exc
    return profile, path


def _official_metrics_status(profile_status: str) -> str:
    if profile_status == "submission_ready_pending_official_scoring":
        return "pending_organizer_scoring"
    if profile_status == "candidate_ready_for_final_freeze":
        return "final_freeze_complete"
    raise BundleError(f"acceptance_profile has unsupported final-package status: {profile_status}")


def _final_model_specs(profile: AcceptanceProfile) -> dict[str, dict[str, object]]:
    return {
        "sensor_v1": profile.models.get("sensor", {}),
        "scene_v1": profile.models.get("scene", {}),
        "decision_v1": profile.models.get("decision", {}),
        "det_ir_base": profile.states["base"]["detectors"]["IR"],
        "det_sar_base": profile.states["base"]["detectors"]["SAR"],
        "det_ir_incremental": profile.states["incremental_candidate"]["detectors"]["IR"],
        "det_sar_incremental": profile.states["incremental_candidate"]["detectors"]["SAR"],
    }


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
    (staging_root / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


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


def _final_bundle_root_name(identity: dict[str, str]) -> str:
    return "_".join(
        identity[field]
        for field in ("organization", "contact_name", "work_name", "phone")
    )


def _copy_final_inputs(
    *,
    payload: dict[str, Any],
    manifest_base: Path,
    repo_root: Path,
    staging_root: Path,
    identity: dict[str, str],
    acceptance_profile: AcceptanceProfile,
    acceptance_profile_path: Path,
) -> dict[str, Any]:
    material_values = _require_exact_mapping(
        payload.get("materials"), field="materials", required=FINAL_MATERIAL_DESTINATIONS
    )
    material_suffixes = {
        "registration_form": {".doc", ".docx", ".pdf"},
        "overall_design_report": {".doc", ".docx", ".pdf"},
        "technical_presentation": {".ppt", ".pptx", ".pdf"},
        "execution_guide": {".md", ".txt", ".doc", ".docx", ".pdf"},
        "demo_video": {".mp4", ".avi", ".mov"},
        "dataset_description": {".md", ".txt", ".doc", ".docx", ".pdf"},
    }
    copied_materials: dict[str, dict[str, Any]] = {}
    for key, destination_stem in FINAL_MATERIAL_DESTINATIONS.items():
        source = _resolve_input_file(
            manifest_base,
            material_values[key],
            field=f"materials.{key}",
            suffixes=material_suffixes[key],
        )
        destination = staging_root / f"{destination_stem}{source.suffix.lower()}"
        _copy_file(source, destination)
        copied_materials[key] = {
            "path": destination.relative_to(staging_root).as_posix(),
            "sha256": _sha256(destination),
        }

    fps_values = _require_exact_mapping(
        payload.get("fps_evidence"), field="fps_evidence", required=FINAL_FPS_DESTINATIONS
    )
    fps_sources: dict[str, Path] = {}
    for key in FINAL_FPS_DESTINATIONS:
        suffixes = {".json"} if key == "benchmark_report" else {".txt", ".log"}
        fps_sources[key] = _resolve_input_file(
            manifest_base,
            fps_values[key],
            field=f"fps_evidence.{key}",
            suffixes=suffixes,
        )
    fps_report = _validate_fps_report(fps_sources["benchmark_report"], fps_label=identity["fps_label"])
    copied_fps: dict[str, dict[str, Any]] = {}
    for key, destination_name in FINAL_FPS_DESTINATIONS.items():
        destination = staging_root / "FPS证明" / destination_name
        _copy_file(fps_sources[key], destination)
        copied_fps[key] = {
            "path": destination.relative_to(staging_root).as_posix(),
            "sha256": _sha256(destination),
        }

    result_values = _require_exact_mapping(
        payload.get("results"), field="results", required=FINAL_RESULT_DIRECTORIES
    )
    official_result_root = staging_root / f"{identity['entry_id']}_FPS指标{identity['fps_label']}"
    copied_results: dict[str, dict[str, Any]] = {}
    result_file_names: dict[str, tuple[str, ...]] = {}
    for key, directory_name in FINAL_RESULT_DIRECTORIES.items():
        source = _resolve_input_directory(manifest_base, result_values[key], field=f"results.{key}")
        files = _validate_prediction_directory(source, field=f"results.{key}")
        result_file_names[key] = tuple(file_path.name for file_path in files)
        destination = official_result_root / directory_name / "目标检测识别模块"
        for file_path in files:
            _copy_file(file_path, destination / file_path.name)
        copied_results[key] = {
            "path": destination.relative_to(staging_root).as_posix(),
            "prediction_files": len(files),
            "prediction_names": list(result_file_names[key]),
        }
    if result_file_names["base_model_base_test"] != result_file_names["incremental_model_base_test"]:
        raise BundleError("base-test prediction filenames must match before and after incremental learning")

    om_values = _require_exact_mapping(payload.get("om_models"), field="om_models", required=FINAL_OM_MODEL_IDS)
    expected_model_specs = _final_model_specs(acceptance_profile)
    copied_models: dict[str, dict[str, Any]] = {}
    for model_id in FINAL_OM_MODEL_IDS:
        source = _resolve_input_file(
            manifest_base,
            om_values[model_id],
            field=f"om_models.{model_id}",
            suffixes={".om"},
        )
        spec = expected_model_specs[model_id]
        expected_version = spec.get("version") if isinstance(spec, dict) else None
        expected_hash = spec.get("sha256") if isinstance(spec, dict) else None
        if not isinstance(expected_version, str) or not isinstance(expected_hash, str):
            raise BundleError(f"acceptance_profile lacks version or SHA256 for {model_id}")
        actual_hash = _sha256(source)
        if actual_hash != expected_hash.lower():
            raise BundleError(f"om_models.{model_id} SHA256 does not match acceptance_profile")
        destination = staging_root / "全部软件程序源代码及说明" / "模型" / f"{model_id}.om"
        _copy_file(source, destination)
        copied_models[model_id] = {
            "path": destination.relative_to(staging_root).as_posix(),
            "version": expected_version,
            "sha256": actual_hash,
        }

    profile_destination = staging_root / "全部软件程序源代码及说明" / "验收配置.yaml"
    _copy_file(acceptance_profile_path, profile_destination)

    source_root = staging_root / "全部软件程序源代码及说明" / "源码"
    for relative in collect_tracked_files(repo_root):
        _copy_file(repo_root / relative, source_root / relative)

    return {
        "materials": copied_materials,
        "fps_evidence": copied_fps,
        "fps": fps_report,
        "results": copied_results,
        "om_models": copied_models,
        "acceptance_profile": {
            "path": profile_destination.relative_to(staging_root).as_posix(),
            "sha256": acceptance_profile.sha256,
            "status": acceptance_profile.payload["status"],
        },
    }


def validate_final_bundle(zip_path: Path) -> dict[str, Any]:
    """Validate a complete competition archive and every whitelisted payload."""

    if not zip_path.is_file():
        raise BundleError(f"final bundle does not exist: {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise BundleError(f"corrupt ZIP member: {bad_member}")
        members = [item for item in archive.infolist() if not item.is_dir()]
        roots = {PurePosixPath(item.filename).parts[0] for item in members}
        if len(roots) != 1:
            raise BundleError("final bundle must have exactly one top-level directory")
        root_name = next(iter(roots))
        for item in members:
            _validate_member_name(item.filename, root_name)
            relative = PurePosixPath(item.filename).relative_to(root_name)
            if any(part in {".git", ".venv", ".worktrees", "__pycache__", ".pytest_cache"} for part in relative.parts):
                raise BundleError(f"banned path in final bundle: {relative}")
            if any(part.casefold() in {"ground_truth", "ground-truth", "test_gt"} for part in relative.parts):
                raise BundleError(f"test ground truth must not be included: {relative}")

        manifest_name = f"{root_name}/PACKAGE_MANIFEST.json"
        sums_name = f"{root_name}/SHA256SUMS.txt"
        try:
            manifest = json.loads(archive.read(manifest_name).decode("utf-8"))
            checksums = _parse_checksum_lines(archive.read(sums_name).decode("utf-8"))
        except KeyError as exc:
            raise BundleError("final bundle lacks required package metadata") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError("final bundle package metadata is invalid") from exc
        if manifest.get("schema_version") != "xa_final_submission_bundle_v1":
            raise BundleError("final bundle manifest has the wrong schema")
        if manifest.get("bundle_status") != "final_submission_ready":
            raise BundleError("final bundle is not marked ready")
        if manifest.get("source_commit") is None:
            raise BundleError("final bundle lacks source commit identity")
        identity = _validated_identity(manifest.get("identity"))
        if root_name != _final_bundle_root_name(identity):
            raise BundleError("final bundle root does not match its declared identity")
        archive_names = {item.filename for item in members}
        acceptance_profile = manifest.get("acceptance_profile")
        profile_status = acceptance_profile.get("status") if isinstance(acceptance_profile, dict) else None
        if (
            not isinstance(acceptance_profile, dict)
            or profile_status not in _FINAL_PACKAGE_PROFILE_STATUSES
            or not isinstance(acceptance_profile.get("path"), str)
            or f"{root_name}/{acceptance_profile['path']}" not in archive_names
        ):
            raise BundleError("final bundle lacks a submission-ready acceptance profile")
        if manifest.get("official_metrics_status") != _official_metrics_status(profile_status):
            raise BundleError("final bundle official metric status does not match its acceptance profile")
        materials = _require_exact_mapping(
            manifest.get("materials"), field="final materials", required=FINAL_MATERIAL_DESTINATIONS
        )
        fps_evidence = _require_exact_mapping(
            manifest.get("fps_evidence"), field="final FPS evidence", required=FINAL_FPS_DESTINATIONS
        )
        for field, entries in (("materials", materials), ("fps_evidence", fps_evidence)):
            for key, entry in entries.items():
                if (
                    not isinstance(entry, dict)
                    or not isinstance(entry.get("path"), str)
                    or f"{root_name}/{entry['path']}" not in archive_names
                ):
                    raise BundleError(f"final {field}.{key} file is missing")
        results = manifest.get("results")
        models = manifest.get("om_models")
        if not isinstance(results, dict) or set(results) != set(FINAL_RESULT_DIRECTORIES):
            raise BundleError("final bundle does not contain exactly three result sets")
        if not isinstance(models, dict) or set(models) != set(FINAL_OM_MODEL_IDS):
            raise BundleError("final bundle does not contain the required OM model set")
        for model_id, model in models.items():
            if (
                not isinstance(model, dict)
                or not isinstance(model.get("path"), str)
                or f"{root_name}/{model['path']}" not in archive_names
            ):
                raise BundleError(f"final bundle model is missing: {model_id}")
        for result_id, result in results.items():
            if not isinstance(result, dict) or not isinstance(result.get("path"), str):
                raise BundleError(f"final result declaration is invalid: {result_id}")
            names = result.get("prediction_names")
            if not isinstance(names, list) or result.get("prediction_files") != len(names) or not names:
                raise BundleError(f"final result inventory is invalid: {result_id}")
            if any(f"{root_name}/{result['path']}/{name}" not in archive_names for name in names):
                raise BundleError(f"final result inventory has missing files: {result_id}")

        expected_paths = {
            PurePosixPath(item.filename).relative_to(root_name).as_posix()
            for item in members
            if item.filename != sums_name
        }
        if set(checksums) != expected_paths:
            raise BundleError("final SHA256SUMS does not cover exactly the package files")
        for relative, (expected_hash, expected_size) in checksums.items():
            payload_bytes = archive.read(f"{root_name}/{relative}")
            if hashlib.sha256(payload_bytes).hexdigest() != expected_hash or len(payload_bytes) != expected_size:
                raise BundleError(f"SHA256 mismatch for {relative}")

    return {
        "root_name": root_name,
        "file_count": len(members),
        "bundle_status": "final_submission_ready",
        "result_sets": len(results),
        "om_models": len(models),
    }


def build_final_bundle(
    *,
    repo_root: Path,
    inputs_manifest: Path,
    output_dir: Path,
    build_date: str,
    overwrite: bool = False,
) -> BundleResult:
    """Build the complete final archive from an explicit local whitelist."""

    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    if not repo_root.is_dir():
        raise BundleError(f"repo_root does not exist: {repo_root}")
    try:
        datetime.strptime(build_date, "%Y%m%d")
    except ValueError as exc:
        raise BundleError("build_date must use YYYYMMDD") from exc
    _require_clean_git_checkout(repo_root)
    payload, manifest_base = _load_final_inputs(inputs_manifest)
    identity = _validated_identity(payload.get("identity"))
    acceptance_profile, acceptance_profile_path = _load_final_acceptance_profile(
        manifest_base, payload.get("acceptance_profile")
    )
    root_name = _final_bundle_root_name(identity)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"{root_name}.zip"
    sha256_path = output_dir / f"{root_name}.zip.sha256.txt"
    manifest_path = output_dir / f"{root_name}.manifest.json"
    if not overwrite and any(path.exists() for path in (zip_path, sha256_path, manifest_path)):
        raise BundleError(f"final bundle output already exists: {zip_path}")

    with tempfile.TemporaryDirectory(prefix="xa_final_submission_stage_", dir=output_dir) as temp_directory:
        staging_parent = Path(temp_directory)
        staging_root = staging_parent / root_name
        staging_root.mkdir()
        copied = _copy_final_inputs(
            payload=payload,
            manifest_base=manifest_base,
            repo_root=repo_root,
            staging_root=staging_root,
            identity=identity,
            acceptance_profile=acceptance_profile,
            acceptance_profile_path=acceptance_profile_path,
        )
        package_manifest = {
            "schema_version": "xa_final_submission_bundle_v1",
            "bundle_status": "final_submission_ready",
            "build_date": build_date,
            "source_commit": _git_head(repo_root),
            "identity": identity,
            "acceptance_profile": copied["acceptance_profile"],
            "official_metrics_status": _official_metrics_status(copied["acceptance_profile"]["status"]),
            "materials": copied["materials"],
            "fps_evidence": copied["fps_evidence"],
            "fps_summary": {
                key: copied["fps"][key]
                for key in ("backend", "processed_frames", "total_elapsed_ms", "end_to_end_fps")
            },
            "results": copied["results"],
            "om_models": copied["om_models"],
            "test_ground_truth_included": False,
        }
        (staging_root / "PACKAGE_MANIFEST.json").write_text(
            json.dumps(package_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _write_checksums(staging_root)
        _zip_directory(staging_parent, staging_root, zip_path, build_date)

    validation = validate_final_bundle(zip_path)
    package_hash = _sha256(zip_path)
    sha256_path.write_text(f"{package_hash}  {zip_path.name}\n", encoding="utf-8", newline="\n")
    manifest_path.write_text(
        json.dumps(
            {
                "zip_path": zip_path.name,
                "zip_sha256": package_hash,
                "file_count": validation["file_count"],
                "bundle_validation": validation,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return BundleResult(
        zip_path=zip_path,
        sha256_path=sha256_path,
        manifest_path=manifest_path,
        file_count=validation["file_count"],
        sha256=package_hash,
    )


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
    parser = argparse.ArgumentParser(description="Build an XA-202601 candidate or final submission bundle.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--artifact-root", type=Path, help="Candidate-package artifact root.")
    parser.add_argument("--final-inputs", type=Path, help="Final-package xa_final_submission_inputs_v1 JSON manifest.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-date", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--verify-runtime", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.final_inputs is not None and args.artifact_root is not None:
            raise BundleError("--final-inputs and --artifact-root select different package modes")
        if args.final_inputs is not None:
            result = build_final_bundle(
                repo_root=args.repo_root,
                inputs_manifest=args.final_inputs,
                output_dir=args.output_dir,
                build_date=args.build_date,
                overwrite=args.overwrite,
            )
            bundle_status = "final_submission_ready"
        else:
            if args.artifact_root is None:
                raise BundleError("--artifact-root is required unless --final-inputs is used")
            result = build_bundle(
                repo_root=args.repo_root,
                artifact_root=args.artifact_root,
                output_dir=args.output_dir,
                build_date=args.build_date,
                verify_runtime=args.verify_runtime,
                overwrite=args.overwrite,
            )
            bundle_status = "candidate"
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
                "bundle_status": bundle_status,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
