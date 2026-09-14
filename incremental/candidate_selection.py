"""Deterministically select R2-only incremental detector candidates."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import yaml


_CONFIG_KEYS = {
    "schema_version",
    "round",
    "data_version",
    "selection_split",
    "new_map50_tie_tolerance",
    "sensors",
}
_CANDIDATE_KEYS = {
    "candidate_id",
    "sensor_type",
    "data_version",
    "selection_stage",
    "selection_split",
    "new_class_map50",
    "old_class_proxy_map50",
    "teacher_drift",
    "update_latency_ms",
    "saturation_passed",
}
_SENSORS = ("IR", "SAR")


class CandidateSelectionError(ValueError):
    """Raised when candidate metrics cannot be used for R2 selection."""


@dataclass(frozen=True, slots=True)
class CandidateSelectionConfig:
    round_name: str
    data_version: str
    selection_split: str
    new_map50_tie_tolerance: float
    sensors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidateMetric:
    candidate_id: str
    sensor_type: str
    data_version: str
    selection_stage: str
    selection_split: str
    new_class_map50: float
    old_class_proxy_map50: float
    teacher_drift: float
    update_latency_ms: float
    saturation_passed: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "sensor_type": self.sensor_type,
            "data_version": self.data_version,
            "selection_stage": self.selection_stage,
            "selection_split": self.selection_split,
            "new_class_map50": self.new_class_map50,
            "old_class_proxy_map50": self.old_class_proxy_map50,
            "teacher_drift": self.teacher_drift,
            "update_latency_ms": self.update_latency_ms,
            "saturation_passed": self.saturation_passed,
        }


def _mapping(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise CandidateSelectionError(f"{field} must be an object")
    return dict(value)


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CandidateSelectionError(f"{field} must be a non-empty string")
    return value.strip()


def _number(value: object, field: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CandidateSelectionError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise CandidateSelectionError(f"{field} must be a finite number >= {minimum}")
    return result


def _score(value: object, field: str) -> float:
    score = _number(value, field)
    if score > 1.0:
        raise CandidateSelectionError(f"{field} must be within [0, 1]")
    return score


def parse_selection_config(value: object) -> CandidateSelectionConfig:
    raw = _mapping(value, "selection config")
    if set(raw) != _CONFIG_KEYS:
        raise CandidateSelectionError("selection config fields do not match schema")
    if raw["schema_version"] != "xa_incremental_candidate_selection_v1":
        raise CandidateSelectionError("unsupported selection config schema_version")
    round_name = _text(raw["round"], "round")
    if round_name != "incremental_round_1":
        raise CandidateSelectionError("round must be incremental_round_1")
    data_version = _text(raw["data_version"], "data_version")
    selection_split = _text(raw["selection_split"], "selection_split")
    if selection_split != "val":
        raise CandidateSelectionError("selection_split must be val")
    tolerance = _number(raw["new_map50_tie_tolerance"], "new_map50_tie_tolerance")
    if tolerance > 0.05:
        raise CandidateSelectionError("new_map50_tie_tolerance must not exceed 0.05")
    sensors_raw = raw["sensors"]
    if not isinstance(sensors_raw, list) or tuple(sensors_raw) != _SENSORS:
        raise CandidateSelectionError("sensors must be exactly ['IR', 'SAR']")
    return CandidateSelectionConfig(
        round_name=round_name,
        data_version=data_version,
        selection_split=selection_split,
        new_map50_tie_tolerance=tolerance,
        sensors=_SENSORS,
    )


def _parse_candidate(value: object) -> CandidateMetric:
    raw = _mapping(value, "candidate")
    if set(raw) != _CANDIDATE_KEYS:
        raise CandidateSelectionError("candidate fields do not match schema")
    sensor = _text(raw["sensor_type"], "sensor_type")
    if sensor not in _SENSORS:
        raise CandidateSelectionError("sensor_type must be IR or SAR")
    saturated = raw["saturation_passed"]
    if not isinstance(saturated, bool) or not saturated:
        raise CandidateSelectionError("saturation_passed must be true; saturated candidates are ineligible")
    return CandidateMetric(
        candidate_id=_text(raw["candidate_id"], "candidate_id"),
        sensor_type=sensor,
        data_version=_text(raw["data_version"], "data_version"),
        selection_stage=_text(raw["selection_stage"], "selection_stage"),
        selection_split=_text(raw["selection_split"], "selection_split"),
        new_class_map50=_score(raw["new_class_map50"], "new_class_map50"),
        old_class_proxy_map50=_score(raw["old_class_proxy_map50"], "old_class_proxy_map50"),
        teacher_drift=_number(raw["teacher_drift"], "teacher_drift"),
        update_latency_ms=_number(raw["update_latency_ms"], "update_latency_ms", minimum=0.000001),
        saturation_passed=saturated,
    )


def _validate_scope(config: CandidateSelectionConfig, candidate: CandidateMetric) -> None:
    if candidate.data_version != config.data_version:
        raise CandidateSelectionError(
            f"candidate {candidate.candidate_id} data_version must be {config.data_version}"
        )
    if candidate.selection_stage != config.round_name:
        raise CandidateSelectionError(
            f"candidate {candidate.candidate_id} selection_stage must be {config.round_name}"
        )
    if candidate.selection_split != config.selection_split:
        raise CandidateSelectionError(
            f"candidate {candidate.candidate_id} selection_split must be {config.selection_split}"
        )


def _rank(candidates: Sequence[CandidateMetric], tolerance: float) -> list[CandidateMetric]:
    best_new = max(candidate.new_class_map50 for candidate in candidates)
    near_best = [
        candidate for candidate in candidates if best_new - candidate.new_class_map50 <= tolerance
    ]
    return sorted(
        near_best,
        key=lambda candidate: (
            -candidate.old_class_proxy_map50,
            candidate.teacher_drift,
            candidate.update_latency_ms,
            candidate.candidate_id,
        ),
    )


def select_incremental_candidates(
    config_value: CandidateSelectionConfig | object, candidates_value: Sequence[object]
) -> dict[str, object]:
    """Select one IR and one SAR candidate using R2 validation evidence only."""
    config = (
        config_value
        if isinstance(config_value, CandidateSelectionConfig)
        else parse_selection_config(config_value)
    )
    candidates = [_parse_candidate(value) for value in candidates_value]
    if not candidates:
        raise CandidateSelectionError("at least one candidate per sensor is required")
    ids = [candidate.candidate_id for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise CandidateSelectionError("candidate_id values must be unique")
    selected: dict[str, dict[str, object]] = {}
    rejected: dict[str, list[dict[str, object]]] = {}
    for sensor in config.sensors:
        scoped = [candidate for candidate in candidates if candidate.sensor_type == sensor]
        if not scoped:
            raise CandidateSelectionError(f"missing {sensor} candidate metrics")
        for candidate in scoped:
            _validate_scope(config, candidate)
        eligible = []
        blocked = {}
        for candidate in scoped:
            if candidate.old_class_proxy_map50 <= 0.0:
                blocked[candidate.candidate_id] = "old_class_retention_unproven"
            elif candidate.new_class_map50 <= 0.0:
                blocked[candidate.candidate_id] = "new_class_learning_unproven"
            else:
                eligible.append(candidate)
        if not eligible:
            details = ", ".join(f"{key}: {reason}" for key, reason in sorted(blocked.items()))
            raise CandidateSelectionError(f"{sensor} has no eligible retained candidate ({details})")
        ranked = _rank(eligible, config.new_map50_tie_tolerance)
        winner = ranked[0]
        selected[sensor] = winner.as_dict()
        rejected[sensor] = [
            candidate.as_dict() | {"rejection_reason": blocked.get(candidate.candidate_id, "lower_rank")}
            for candidate in sorted(scoped, key=lambda item: item.candidate_id)
            if candidate.candidate_id != winner.candidate_id
        ]
    return {
        "schema_version": "xa_incremental_candidate_selection_report_v1",
        "status": "selected_pending_official_metrics",
        "official_metrics_required": True,
        "selection_evidence": {
            "data_version": config.data_version,
            "selection_stage": config.round_name,
            "selection_split": config.selection_split,
        },
        "selection_policy": {
            # This is a viability check, not a KRR or official-score guarantee.
            "retention_gate": "positive_new_and_old_r2_validation_map50",
            "new_map50_tie_tolerance": config.new_map50_tie_tolerance,
            "ranking": [
                "highest_new_class_map50",
                "highest_old_class_proxy_map50_within_new_map50_tolerance",
                "lowest_teacher_drift",
                "lowest_update_latency_ms",
                "candidate_id",
            ],
        },
        "selected": selected,
        "rejected": rejected,
    }


def load_selection_config(path: str | Path) -> CandidateSelectionConfig:
    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise CandidateSelectionError(f"unable to read selection config: {source}") from exc
    return parse_selection_config(raw)


def load_candidate_metrics(path: str | Path) -> list[object]:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CandidateSelectionError(f"unable to read candidate metrics: {source}") from exc
    payload = _mapping(raw, "candidate metrics")
    if set(payload) != {"candidates"} or not isinstance(payload["candidates"], list):
        raise CandidateSelectionError("candidate metrics must contain only a candidates array")
    return list(payload["candidates"])
