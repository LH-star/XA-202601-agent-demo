"""Report repository readiness without inventing external competition results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from common.errors import ConfigError
from common.serialization import dumps_json
from pipeline.model_registry import load_model_registry


SCHEMA_VERSION = "xa_project_readiness_v1"
EXTERNAL_BLOCKERS = (
    {
        "blocker_id": "official_incremental_evaluation",
        "status": "blocked_external",
        "reason": "official_incremental_test_set_required_for_new_map50_and_krr",
    },
    {
        "blocker_id": "competition_submission_bundle",
        "status": "blocked_external",
        "reason": "final_bundle_waits_for_official_incremental_metrics_and_hidden_test_input",
    },
)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _assert_finite(value: Any, path: str = "root") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number at {path}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"JSON object key at {path} must be a non-empty string")
            _assert_finite(item, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON evidence {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON evidence must be an object: {path}")
    _assert_finite(payload)
    return payload


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _gate(
    repo_root: Path,
    gate_id: str,
    evidence: Sequence[str],
    validator: Callable[[Path], None],
) -> dict[str, Any]:
    try:
        validator(repo_root)
    except (
        AttributeError,
        ConfigError,
        OSError,
        TypeError,
        UnicodeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        return {
            "gate_id": gate_id,
            "status": "failed",
            "evidence": list(evidence),
            "reason": str(exc),
        }
    return {
        "gate_id": gate_id,
        "status": "passed",
        "evidence": list(evidence),
    }


def _require_files(*relative_paths: str) -> Callable[[Path], None]:
    def validate(repo_root: Path) -> None:
        missing = [path for path in relative_paths if not (repo_root / path).is_file()]
        _require(not missing, f"missing required files: {missing}")

    return validate


def _validate_canonical_data(repo_root: Path) -> None:
    config_path = repo_root / "configs/data_split_v1.yaml"
    manifest_path = repo_root / "docs/base_split_manifest.csv"
    _require(config_path.is_file(), f"missing required file: {config_path}")
    _require(manifest_path.is_file(), f"missing required file: {manifest_path}")
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid canonical split config: {config_path}") from exc
    _require(isinstance(config, dict), "canonical split config must be an object")
    _require(config.get("version") == "base_split_v1", "canonical split version must be base_split_v1")
    _require(config.get("seed") == 20260705, "canonical split seed must be 20260705")
    _require(config.get("group_span") == 10, "canonical split group_span must be 10")
    expected = {"train": 540, "val": 104, "test": 106}
    _require(config.get("expected_counts") == expected, "canonical split expected_counts mismatch")
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"unable to read canonical manifest: {manifest_path}") from exc
    counts = Counter(row.get("split") for row in rows)
    _require(len(rows) == 750, "canonical manifest must contain 750 rows")
    _require(dict(counts) == expected, f"canonical manifest split counts mismatch: {dict(counts)}")


def _validate_status_json(
    relative_path: str,
    expected_status: str,
    extra: Callable[[dict[str, Any]], None] | None = None,
) -> Callable[[Path], None]:
    def validate(repo_root: Path) -> None:
        path = repo_root / relative_path
        _require(path.is_file(), f"missing JSON evidence: {path}")
        payload = _load_json(path)
        _require(
            payload.get("status") == expected_status,
            f"{relative_path} status must be {expected_status}",
        )
        if extra is not None:
            extra(payload)

    return validate


def _validate_scene(payload: dict[str, Any]) -> None:
    _require(payload.get("split") == "test", "scene_v1 must use the frozen test split")
    _require(payload.get("test_samples") == 106, "scene_v1 test_samples must be 106")
    _require(payload.get("onnx_cpu_alignment", {}).get("status") == "pass", "scene_v1 ONNX alignment must pass")


def _validate_detector(sensor: str, test_samples: int) -> Callable[[dict[str, Any]], None]:
    def validate(payload: dict[str, Any]) -> None:
        _require(payload.get("sensor_type") == sensor, f"detector sensor_type must be {sensor}")
        _require(payload.get("split") == "test", "detector metrics must use test")
        _require(payload.get("test_samples") == test_samples, f"{sensor} test_samples mismatch")
        _require(payload.get("metrics", {}).get("map50") is not None, f"{sensor} map50 is missing")
        _require(payload.get("onnx_cpu_alignment", {}).get("status") == "pass", f"{sensor} ONNX alignment must pass")

    return validate


def _validate_decision_review(payload: dict[str, Any]) -> None:
    promotion = payload.get("promotion", {})
    metrics = payload.get("metrics", {})
    _require(payload.get("evaluation_split") == "val", "Decision v2 review must use val")
    _require(payload.get("test_used") is False, "Decision v2 review must not use test")
    _require(promotion.get("promoted") is False, "Decision v2 candidate must remain unpromoted")
    _require(promotion.get("registry_mutated") is False, "Decision v2 review must not mutate registry")
    _require(promotion.get("pipeline_mutated") is False, "Decision v2 review must not mutate Pipeline")
    _require(
        metrics.get("candidate_map50") <= metrics.get("rule_map50"),
        "unpromoted Decision v2 evidence must not outperform the selected rule baseline",
    )


def _validate_formal_onnx(payload: dict[str, Any]) -> None:
    parity = payload.get("final_detection_parity", {})
    result = payload.get("result", {})
    _require(payload.get("runtime") == "onnx", "formal Pipeline runtime must be onnx")
    _require(parity.get("ir") == "pass" and parity.get("sar") == "pass", "IR/SAR ONNX parity must pass")
    _require(result.get("fallback_used") is False, "formal known-sensor ONNX smoke must not use fallback")


def _validate_deployment(payload: dict[str, Any]) -> None:
    atc = payload.get("atc", {})
    models = payload.get("models", [])
    _require(len(models) == 4, "deployment preflight must cover four formal models")
    _require(all(model.get("onnx_check") == "pass" for model in models), "all ONNX checks must pass")
    _require(atc.get("executed") is False, "ATC must remain unexecuted before real hardware validation")
    _require(atc.get("om_generated") is False, "OM must not be claimed before real ATC execution")


def _finite_number(value: Any, name: str, *, positive: bool = False) -> None:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)),
        f"{name} must be a finite number",
    )
    if positive:
        _require(float(value) > 0.0, f"{name} must be positive")


def _validate_ascend_auto(payload: dict[str, Any]) -> None:
    """Validate compact, tracked evidence from the anonymous 310B4 smoke run."""

    _require(payload.get("backend") == "ascend310b4_acl", "Ascend auto evidence must use ascend310b4_acl")
    device = payload.get("device")
    _require(isinstance(device, dict), "Ascend auto evidence must include device metadata")
    _require(device.get("soc_version") == "Ascend310B4", "Ascend auto evidence must target Ascend310B4")

    sensor = payload.get("sensor_v1")
    _require(isinstance(sensor, dict), "Ascend auto evidence must include sensor_v1")
    sensor_parity = sensor.get("acl_semantic_parity")
    _require(isinstance(sensor_parity, dict), "sensor_v1 must include ACL semantic parity")
    _require(sensor_parity.get("status") == "pass", "sensor_v1 ACL semantic parity must pass")
    _require(
        sensor_parity.get("expected_sensor") == sensor_parity.get("actual_sensor"),
        "sensor_v1 expected and actual sensor must match",
    )
    _finite_number(sensor_parity.get("max_probability_delta"), "sensor_v1 max_probability_delta")
    _finite_number(
        sensor_parity.get("max_probability_delta_allowed"),
        "sensor_v1 max_probability_delta_allowed",
        positive=True,
    )
    _require(
        float(sensor_parity["max_probability_delta"])
        <= float(sensor_parity["max_probability_delta_allowed"]),
        "sensor_v1 probability drift exceeds its allowed limit",
    )

    routing = payload.get("anonymous_routing_smoke")
    _require(isinstance(routing, dict), "Ascend auto evidence must include anonymous routing smoke")
    input_filenames = routing.get("input_filenames")
    _require(
        input_filenames == ["frame_000001.png", "frame_000002.png"],
        "anonymous routing smoke must use the two anonymized frame names",
    )
    routes = routing.get("routes")
    _require(isinstance(routes, list), "anonymous routing smoke routes must be a list")
    expected_routes = {
        "IR": ("det_ir", "det_ir"),
        "SAR": ("det_sar", "det_sar"),
    }
    observed_sensors: set[str] = set()
    for route in routes:
        _require(isinstance(route, dict), "anonymous routing smoke route must be an object")
        sensor_type = route.get("resolved_sensor")
        _require(sensor_type in expected_routes, "anonymous routing smoke has an unsupported sensor")
        _require(sensor_type not in observed_sensors, "anonymous routing smoke must contain one route per sensor")
        observed_sensors.add(sensor_type)
        requested, resolved = expected_routes[sensor_type]
        _require(route.get("requested_detector_id") == requested, f"{sensor_type} requested detector mismatch")
        _require(route.get("resolved_detector_id") == resolved, f"{sensor_type} resolved detector mismatch")
        _require(route.get("fallback_used") is False, f"{sensor_type} anonymous route must not use fallback")
        _finite_number(route.get("sensor_confidence"), f"{sensor_type} sensor confidence", positive=True)
    _require(observed_sensors == set(expected_routes), "anonymous routing smoke must cover both IR and SAR")

    benchmark = payload.get("full_disk_to_result_benchmark")
    _require(isinstance(benchmark, dict), "Ascend auto evidence must include full-disk benchmark")
    _require(benchmark.get("warmup_runs") == 10, "Ascend auto benchmark warmup_runs must be 10")
    _require(benchmark.get("measured_runs") == 30, "Ascend auto benchmark measured_runs must be 30")
    _require(benchmark.get("processed_frames") == 30, "Ascend auto benchmark processed_frames must be 30")
    _require(benchmark.get("input_image_count") == 2, "Ascend auto benchmark must use two anonymous input images")
    _require(
        benchmark.get("measurement_scope") == "full_disk_to_result_file",
        "Ascend auto benchmark must cover full_disk_to_result_file",
    )
    stages = benchmark.get("included_stages")
    _require(isinstance(stages, list), "Ascend auto benchmark included_stages must be a list")
    _require(
        {"image_decode", "pipeline", "yolo_result_write"}.issubset(stages),
        "Ascend auto benchmark must include decode, pipeline, and result write",
    )
    _finite_number(benchmark.get("avg_latency_ms"), "Ascend auto average latency", positive=True)
    _finite_number(benchmark.get("p95_latency_ms"), "Ascend auto p95 latency", positive=True)
    _finite_number(benchmark.get("end_to_end_fps"), "Ascend auto end-to-end FPS", positive=True)

    promotion = payload.get("promotion")
    _require(isinstance(promotion, dict), "Ascend auto evidence must include promotion state")
    _require(
        promotion.get("incremental_candidate_promoted") is False,
        "Ascend auto evidence must keep the incremental candidate unpromoted",
    )


def _validate_incremental(payload: dict[str, Any]) -> None:
    saturation = payload.get("retrained_candidate", {}).get("saturation_gate", {})
    promotion = payload.get("retrained_candidate", {}).get("promotion", {})
    official = payload.get("official_metrics", {})
    _require(payload.get("test_used") is False, "incremental handoff must not use unreleased official test")
    _require(saturation.get("status") == "passed", "retrained saturation gate must pass")
    _require(saturation.get("images_scanned") == 140, "retrained saturation scan must cover 140 images")
    _require(saturation.get("saturated_images") == 0, "saturated_images must be zero")
    _require(promotion.get("promoted") is False, "incremental candidate must remain unpromoted")
    _require(promotion.get("registry_mutated") is False, "incremental review must not mutate registry")
    _require(promotion.get("pipeline_mutated") is False, "incremental review must not mutate Pipeline")
    _require(official.get("status") == "not_measured", "official incremental metrics must remain not_measured")
    _require(official.get("new_map50") is None and official.get("krr") is None, "official metrics must remain null")


def _validate_ascend_auto_gate(repo_root: Path) -> None:
    _require_files("tools/package_ascend_release_freeze.py")(repo_root)
    _validate_status_json(
        "docs/metrics/ascend_auto_v7.json",
        "candidate_auto_pipeline_verified",
        _validate_ascend_auto,
    )(repo_root)


def _internal_gates(repo_root: Path) -> list[dict[str, Any]]:
    return [
        _gate(
            repo_root,
            "contracts_v1",
            ("common/contracts_v1.py", "schemas/pipeline_result.schema.json"),
            _require_files("common/contracts_v1.py", "schemas/pipeline_result.schema.json"),
        ),
        _gate(
            repo_root,
            "canonical_data",
            ("configs/data_split_v1.yaml", "docs/base_split_manifest.csv"),
            _validate_canonical_data,
        ),
        _gate(
            repo_root,
            "scene_v1",
            ("docs/metrics/scene_v1.json",),
            _validate_status_json("docs/metrics/scene_v1.json", "formal_local_cpu_validated", _validate_scene),
        ),
        _gate(
            repo_root,
            "det_ir_v1",
            ("docs/metrics/det_ir_v1.json",),
            _validate_status_json("docs/metrics/det_ir_v1.json", "formal_local_cpu_validated", _validate_detector("IR", 83)),
        ),
        _gate(
            repo_root,
            "det_sar_v1",
            ("docs/metrics/det_sar_v1.json",),
            _validate_status_json("docs/metrics/det_sar_v1.json", "formal_local_cpu_validated", _validate_detector("SAR", 23)),
        ),
        _gate(
            repo_root,
            "decision_v2_review",
            ("docs/metrics/decision_v2_gpu_handoff.json",),
            _validate_status_json("docs/metrics/decision_v2_gpu_handoff.json", "candidate_not_promoted", _validate_decision_review),
        ),
        _gate(
            repo_root,
            "formal_onnx_pipeline",
            ("docs/metrics/pipeline_onnx_v1_smoke.json", "configs/model_registry.yaml"),
            _validate_formal_pipeline_gate,
        ),
        _gate(
            repo_root,
            "deployment_preflight",
            ("docs/metrics/deployment_preflight_v1.json",),
            _validate_status_json(
                "docs/metrics/deployment_preflight_v1.json",
                "formal_cpu_onnx_and_atc_preflight_passed",
                _validate_deployment,
            ),
        ),
        _gate(
            repo_root,
            "ascend_auto_v7",
            (
                "docs/metrics/ascend_auto_v7.json",
                "tools/package_ascend_release_freeze.py",
            ),
            _validate_ascend_auto_gate,
        ),
        _gate(
            repo_root,
            "incremental_retrain_gate",
            ("docs/metrics/incremental_round_1_gpu_handoff.json",),
            _validate_status_json(
                "docs/metrics/incremental_round_1_gpu_handoff.json",
                "awaiting_official_evaluation",
                _validate_incremental,
            ),
        ),
    ]


def _validate_formal_pipeline_gate(repo_root: Path) -> None:
    _validate_status_json(
        "docs/metrics/pipeline_onnx_v1_smoke.json",
        "formal_local_cpu_onnx_smoke_passed",
        _validate_formal_onnx,
    )(repo_root)
    registry = load_model_registry(repo_root / "configs/model_registry.yaml")
    required = {
        "scene_v1",
        "decision_v1",
        "scene_v1_onnx",
        "decision_v1_onnx",
        "det_ir_v1",
        "det_sar_v1",
        "det_ir_v1_onnx",
        "det_sar_v1_onnx",
    }
    _require(required.issubset(registry.models), "formal model registry is incomplete")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_prerequisites(repo_root: Path, artifact_root: Path | None) -> dict[str, Any]:
    if artifact_root is None:
        return {"checked": False, "resources": []}
    try:
        registry = load_model_registry(repo_root / "configs/model_registry.yaml")
    except ConfigError as exc:
        return {"checked": True, "resources": [], "error": str(exc)}
    resources: list[dict[str, Any]] = []
    for model_id in sorted(registry.models):
        resource = registry.models[model_id]
        path = (artifact_root / resource.artifact_path).resolve()
        if not path.is_file():
            status = "missing"
        elif resource.sha256 is None:
            status = "sha256_missing"
        elif _sha256(path) != resource.sha256:
            status = "sha256_mismatch"
        else:
            status = "present"
        resources.append(
            {
                "model_id": model_id,
                "backend": resource.backend,
                "artifact_path": resource.artifact_path.as_posix(),
                "status": status,
            }
        )
    return {"checked": True, "resources": resources}


def build_readiness_report(
    repo_root: str | Path,
    *,
    artifact_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build a portable repository report and optional local-resource inventory."""

    root = Path(repo_root).resolve()
    local_root = None if artifact_root is None else Path(artifact_root).resolve()
    gates = _internal_gates(root)
    passed = sum(gate["status"] == "passed" for gate in gates)
    failed = len(gates) - passed
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ready_except_external_blockers" if failed == 0 else "internal_gates_failed",
        "internal_gates": gates,
        "external_blockers": [dict(item) for item in EXTERNAL_BLOCKERS],
        "local_prerequisites": _local_prerequisites(root, local_root),
        "summary": {
            "internal_passed": passed,
            "internal_failed": failed,
            "external_blockers": len(EXTERNAL_BLOCKERS),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check XA-202601 project closeout readiness.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root containing tracked configs and evidence",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help="optional local root used to verify ignored model artifacts",
    )
    parser.add_argument("--output", type=Path, help="optional JSON report output path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = build_readiness_report(args.repo_root, artifact_root=args.artifact_root)
        payload = dumps_json(report, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
    except (ConfigError, OSError, UnicodeError, ValueError) as exc:
        payload = dumps_json(
            {
                "schema_version": SCHEMA_VERSION,
                "status": "internal_gates_failed",
                "error": str(exc),
            },
            indent=2,
        )
        print(payload)
        return 2
    print(payload)
    return 0 if report["status"] == "ready_except_external_blockers" else 2


if __name__ == "__main__":
    raise SystemExit(main())
