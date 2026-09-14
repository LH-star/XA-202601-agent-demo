"""Shared argument handling for Ascend batch submission commands."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from common.errors import ConfigError
from deployment.acceptance import AcceptanceProfile, load_acceptance_profile, validate_acceptance_runtime


def add_ascend_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sensor", choices=("IR", "SAR", "AUTO"), required=True)
    parser.add_argument("--sensor-model", type=Path, help="verified sensor_v1 .om model; required for --sensor AUTO")
    parser.add_argument("--scene-model", type=Path, required=True, help="verified scene .om model")
    parser.add_argument("--decision-model", type=Path, required=True, help="verified decision .om model")
    parser.add_argument("--det-ir-model", type=Path, required=True, help="verified IR detector .om model")
    parser.add_argument("--det-sar-model", type=Path, required=True, help="verified SAR detector .om model")
    parser.add_argument("--det-ir-old-model", type=Path, help="verified old-class IR detector .om model")
    parser.add_argument("--det-sar-old-model", type=Path, help="verified old-class SAR detector .om model")
    parser.add_argument("--sensor-version")
    parser.add_argument("--scene-version")
    parser.add_argument("--decision-version")
    parser.add_argument("--det-ir-version")
    parser.add_argument("--det-sar-version")
    parser.add_argument("--det-ir-old-version")
    parser.add_argument("--det-sar-old-version")
    parser.add_argument("--class-count", type=int, help="active detector class count")
    parser.add_argument("--confidence-threshold", type=float)
    parser.add_argument("--nms-threshold", type=float)
    parser.add_argument("--sensor-minimum-confidence", type=float)
    parser.add_argument("--ir-process-mode")
    parser.add_argument("--sar-process-mode")
    parser.add_argument("--acceptance-profile", type=Path, help="candidate profile that binds model hashes and runtime settings")
    parser.add_argument("--acceptance-state", choices=("base", "incremental_candidate"))
    parser.add_argument("--submission-set", help="official prediction-set role declared by the acceptance profile")
    parser.add_argument("--device-id", type=int, default=0)


def _set_default(args: argparse.Namespace, name: str, value: object) -> None:
    if getattr(args, name) is None:
        setattr(args, name, value)


def _normalise_direct_defaults(args: argparse.Namespace) -> None:
    for name, value in {
        "sensor_version": "sensor_v1@1.0.0",
        "scene_version": "scene_v1@1.0.0",
        "decision_version": "decision_v1@1.0.0",
        "det_ir_version": "det_ir_v1@1.0.0",
        "det_sar_version": "det_sar_v1@1.0.0",
        "det_ir_old_version": "det_ir_opt_v1@1.0.0",
        "det_sar_old_version": "det_sar_opt_v1@1.0.0",
        "class_count": 4,
        "confidence_threshold": 0.25,
        "nms_threshold": 0.45,
        "sensor_minimum_confidence": 0.75,
        "ir_process_mode": "raw",
        "sar_process_mode": "raw",
    }.items():
        _set_default(args, name, value)


def _profile_runtime(args: argparse.Namespace) -> dict[str, object]:
    models = {
        "sensor": {"path": args.sensor_model, "version": args.sensor_version},
        "scene": {"path": args.scene_model, "version": args.scene_version},
        "decision": {"path": args.decision_model, "version": args.decision_version},
        "det_ir": {"path": args.det_ir_model, "version": args.det_ir_version},
        "det_sar": {"path": args.det_sar_model, "version": args.det_sar_version},
    }
    if args.det_ir_old_model is not None or args.det_sar_old_model is not None:
        models["det_ir_old"] = {"path": args.det_ir_old_model, "version": args.det_ir_old_version}
        models["det_sar_old"] = {"path": args.det_sar_old_model, "version": args.det_sar_old_version}
    return {
        "sensor": args.sensor,
        "class_count": args.class_count,
        "confidence_threshold": args.confidence_threshold,
        "nms_threshold": args.nms_threshold,
        "sensor_minimum_confidence": args.sensor_minimum_confidence,
        "ir_process_mode": args.ir_process_mode,
        "sar_process_mode": args.sar_process_mode,
        "models": models,
    }


def prepare_acceptance_context(args: argparse.Namespace) -> tuple[AcceptanceProfile, str, dict[str, object]] | None:
    """Apply a frozen profile before any OM is loaded and validate all identities."""
    if args.acceptance_profile is None:
        if args.acceptance_state is not None:
            raise ConfigError("--acceptance-state requires --acceptance-profile")
        if args.submission_set is not None:
            raise ConfigError("--submission-set requires --acceptance-profile")
        _normalise_direct_defaults(args)
        return None
    if args.acceptance_state is None:
        raise ConfigError("--acceptance-profile requires --acceptance-state")
    profile = load_acceptance_profile(args.acceptance_profile)
    if args.submission_set is not None:
        from deployment.acceptance import submission_set_directory

        submission_set_directory(profile, args.acceptance_state, args.submission_set)
    for name, value in profile.runtime.items():
        _set_default(args, name, value)
    state = profile.states[args.acceptance_state]
    _set_default(args, "class_count", state["class_count"])
    shared = profile.models
    for key, attribute in (("sensor", "sensor_version"), ("scene", "scene_version"), ("decision", "decision_version")):
        if getattr(args, attribute) is None and shared.get(key, {}).get("version") is not None:
            setattr(args, attribute, shared[key]["version"])
    detectors = state["detectors"]
    _set_default(args, "det_ir_version", detectors["IR"]["version"] if isinstance(detectors["IR"], dict) else detectors["IR"])
    _set_default(args, "det_sar_version", detectors["SAR"]["version"] if isinstance(detectors["SAR"], dict) else detectors["SAR"])
    fusion = state.get("fusion")
    if isinstance(fusion, dict) and fusion.get("mode") == "class_partition_v1":
        if args.det_ir_old_model is None or args.det_sar_old_model is None:
            raise ConfigError("fused acceptance state requires --det-ir-old-model and --det-sar-old-model")
        base_detectors = profile.states["base"]["detectors"]
        _set_default(args, "det_ir_old_version", base_detectors["IR"]["version"] if isinstance(base_detectors["IR"], dict) else base_detectors["IR"])
        _set_default(args, "det_sar_old_version", base_detectors["SAR"]["version"] if isinstance(base_detectors["SAR"], dict) else base_detectors["SAR"])
    _normalise_direct_defaults(args)
    runtime = _profile_runtime(args)
    validate_acceptance_runtime(profile, args.acceptance_state, runtime)
    return profile, args.acceptance_state, runtime


def ascend_pipeline_kwargs(args: argparse.Namespace) -> dict[str, object]:
    if args.sensor == "AUTO" and args.sensor_model is None:
        raise ConfigError("sensor=auto requires --sensor-model")
    result: dict[str, object] = {
        "scene_model": args.scene_model,
        "decision_model": args.decision_model,
        "det_ir_model": args.det_ir_model,
        "det_sar_model": args.det_sar_model,
        "det_ir_version": args.det_ir_version,
        "det_sar_version": args.det_sar_version,
        "scene_version": args.scene_version,
        "decision_version": args.decision_version,
        "class_count": args.class_count,
        "confidence_threshold": args.confidence_threshold,
        "nms_threshold": args.nms_threshold,
        "sensor_minimum_confidence": args.sensor_minimum_confidence,
        "ir_process_mode": args.ir_process_mode,
        "sar_process_mode": args.sar_process_mode,
        "device_id": args.device_id,
    }
    if args.sensor_model is not None:
        result["sensor_model"] = args.sensor_model
        result["sensor_version"] = args.sensor_version
    if args.det_ir_old_model is not None or args.det_sar_old_model is not None:
        if args.det_ir_old_model is None or args.det_sar_old_model is None:
            raise ConfigError("det-ir-old-model and det-sar-old-model must be supplied together")
        result.update(
            {
                "det_ir_old_model": args.det_ir_old_model,
                "det_sar_old_model": args.det_sar_old_model,
                "det_ir_old_version": args.det_ir_old_version,
                "det_sar_old_version": args.det_sar_old_version,
            }
        )
    return result
