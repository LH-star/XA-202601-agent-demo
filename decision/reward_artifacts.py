"""Strict JSONL records for leakage-safe decision reward supervision."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from common.contracts import Split


EVIDENCE_VERSION = "decision_reward_v2"
_CANDIDATE_IDS = ("det_ir", "det_sar")
_CANDIDATE_ID_SET = frozenset(_CANDIDATE_IDS)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class DecisionRewardArtifactError(ValueError):
    """Raised when a decision reward artifact violates its offline contract."""


@dataclass(frozen=True, slots=True)
class CandidateProvenance:
    """Identity of the frozen model that emitted one candidate prediction."""

    model_id: str
    model_sha256: str
    model_version: str
    training_manifest_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise DecisionRewardArtifactError("model_id must be a non-empty string")
        if not isinstance(self.model_sha256, str) or not _SHA256_RE.fullmatch(self.model_sha256):
            raise DecisionRewardArtifactError(
                "model_sha256 must be a 64-character lowercase SHA256"
            )
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise DecisionRewardArtifactError("model_version must be a non-empty string")
        if not isinstance(self.training_manifest_sha256, str) or not _SHA256_RE.fullmatch(
            self.training_manifest_sha256
        ):
            raise DecisionRewardArtifactError(
                "training_manifest_sha256 must be a 64-character lowercase SHA256"
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "model_sha256": self.model_sha256,
            "model_version": self.model_version,
            "training_manifest_sha256": self.training_manifest_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateProvenance":
        if not isinstance(value, Mapping):
            raise DecisionRewardArtifactError("candidate provenance must be an object")
        if set(value) != {
            "model_id",
            "model_sha256",
            "model_version",
            "training_manifest_sha256",
        }:
            raise DecisionRewardArtifactError("candidate provenance has unexpected fields")
        return cls(
            model_id=value["model_id"],
            model_sha256=value["model_sha256"],
            model_version=value["model_version"],
            training_manifest_sha256=value["training_manifest_sha256"],
        )


@dataclass(frozen=True, slots=True)
class DecisionRewardRecord:
    """Utilities for both detector candidates on one train or validation frame."""

    frame_id: str
    split: Split | str
    source: str
    fold_id: str | None
    candidate_utilities: Mapping[str, float]
    candidate_provenance: Mapping[str, CandidateProvenance]

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise DecisionRewardArtifactError("frame_id must be a non-empty string")

        try:
            split = Split(self.split)
        except (TypeError, ValueError) as exc:
            raise DecisionRewardArtifactError("split must be train or val") from exc
        if split not in (Split.TRAIN, Split.VAL):
            raise DecisionRewardArtifactError("decision reward records only train and val splits")
        if not isinstance(self.source, str):
            raise DecisionRewardArtifactError("source must be a string")
        if split is Split.TRAIN:
            if self.source != "cross_fitted":
                raise DecisionRewardArtifactError("train records must use cross_fitted source")
            if not isinstance(self.fold_id, str) or not self.fold_id.strip():
                raise DecisionRewardArtifactError("cross_fitted train records require a fold_id")
        else:
            if self.source != "held_out_validation":
                raise DecisionRewardArtifactError(
                    "val records must use held_out_validation source"
                )
            if self.fold_id is not None:
                raise DecisionRewardArtifactError(
                    "held_out_validation records must not have a fold_id"
                )

        utilities = _normalize_utilities(self.candidate_utilities)
        provenance = _normalize_provenance(self.candidate_provenance)

        object.__setattr__(self, "split", split)
        object.__setattr__(self, "candidate_utilities", MappingProxyType(utilities))
        object.__setattr__(self, "candidate_provenance", MappingProxyType(provenance))

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_version": EVIDENCE_VERSION,
            "frame_id": self.frame_id,
            "split": self.split.value,
            "source": self.source,
            "fold_id": self.fold_id,
            "candidate_utilities": dict(self.candidate_utilities),
            "candidate_provenance": {
                candidate_id: self.candidate_provenance[candidate_id].to_dict()
                for candidate_id in _CANDIDATE_IDS
            },
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DecisionRewardRecord":
        if not isinstance(value, Mapping):
            raise DecisionRewardArtifactError("decision reward record must be an object")
        expected_fields = {
            "evidence_version",
            "frame_id",
            "split",
            "source",
            "fold_id",
            "candidate_utilities",
            "candidate_provenance",
        }
        if set(value) != expected_fields:
            raise DecisionRewardArtifactError("decision reward record has unexpected fields")
        if value["evidence_version"] != EVIDENCE_VERSION:
            raise DecisionRewardArtifactError("unsupported decision reward evidence_version")
        raw_provenance = value["candidate_provenance"]
        if not isinstance(raw_provenance, Mapping):
            raise DecisionRewardArtifactError("candidate_provenance must be a mapping")
        return cls(
            frame_id=value["frame_id"],
            split=value["split"],
            source=value["source"],
            fold_id=value["fold_id"],
            candidate_utilities=value["candidate_utilities"],
            candidate_provenance={
                candidate_id: CandidateProvenance.from_dict(provenance)
                for candidate_id, provenance in raw_provenance.items()
            },
        )


def _normalize_utilities(value: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise DecisionRewardArtifactError("candidate_utilities must be a mapping")
    if any(not isinstance(candidate_id, str) for candidate_id in value):
        raise DecisionRewardArtifactError("candidate utility keys must be strings")
    if set(value) != _CANDIDATE_ID_SET:
        raise DecisionRewardArtifactError(
            "candidate utilities must contain exactly det_ir and det_sar"
        )

    normalized: dict[str, float] = {}
    for candidate_id in _CANDIDATE_IDS:
        utility = value[candidate_id]
        if isinstance(utility, bool) or not isinstance(utility, (int, float)):
            raise DecisionRewardArtifactError("candidate utilities must be finite scores in [0, 1]")
        numeric = float(utility)
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise DecisionRewardArtifactError("candidate utilities must be finite scores in [0, 1]")
        normalized[candidate_id] = numeric
    return normalized


def _normalize_provenance(
    value: Mapping[str, CandidateProvenance],
) -> dict[str, CandidateProvenance]:
    if not isinstance(value, Mapping):
        raise DecisionRewardArtifactError("candidate_provenance must be a mapping")
    if any(not isinstance(candidate_id, str) for candidate_id in value):
        raise DecisionRewardArtifactError("candidate provenance keys must be strings")
    if set(value) != _CANDIDATE_ID_SET:
        raise DecisionRewardArtifactError(
            "candidate provenance must contain exactly det_ir and det_sar"
        )

    normalized: dict[str, CandidateProvenance] = {}
    for candidate_id in _CANDIDATE_IDS:
        provenance = value[candidate_id]
        if not isinstance(provenance, CandidateProvenance):
            raise DecisionRewardArtifactError("candidate provenance must use CandidateProvenance")
        normalized[candidate_id] = provenance
    return normalized


def validate_decision_reward_records(
    records: Iterable[DecisionRewardRecord],
) -> tuple[DecisionRewardRecord, ...]:
    """Reject duplicate frames and candidate drift before a JSONL artifact is used."""

    normalized = tuple(records)
    frame_ids: set[str] = set()
    provenance_by_group: dict[
        tuple[Split, str, str | None], tuple[CandidateProvenance, CandidateProvenance]
    ] = {}
    for record in normalized:
        if not isinstance(record, DecisionRewardRecord):
            raise DecisionRewardArtifactError("records must contain DecisionRewardRecord values")
        if record.frame_id in frame_ids:
            raise DecisionRewardArtifactError("duplicate frame_id in decision reward records")
        frame_ids.add(record.frame_id)
        if tuple(record.candidate_utilities) != _CANDIDATE_IDS:
            raise DecisionRewardArtifactError("candidate utility set drift")
        if tuple(record.candidate_provenance) != _CANDIDATE_IDS:
            raise DecisionRewardArtifactError("candidate provenance drift")
        group = (record.split, record.source, record.fold_id)
        provenance = tuple(
            record.candidate_provenance[candidate_id] for candidate_id in _CANDIDATE_IDS
        )
        existing = provenance_by_group.setdefault(group, provenance)
        if existing != provenance:
            raise DecisionRewardArtifactError(
                "candidate provenance drift within split/source/fold group"
            )
    return normalized


def write_decision_reward_records(
    path: str | Path,
    records: Iterable[DecisionRewardRecord],
) -> tuple[DecisionRewardRecord, ...]:
    """Validate and write one standard-JSON record per line."""

    validated = validate_decision_reward_records(records)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(record.to_dict(), allow_nan=False, ensure_ascii=False) + "\n"
        for record in validated
    )
    destination.write_text(payload, encoding="utf-8")
    return validated


def read_decision_reward_records(path: str | Path) -> tuple[DecisionRewardRecord, ...]:
    """Read and validate a standard-JSON decision reward JSONL artifact."""

    source = Path(path)
    records: list[DecisionRewardRecord] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise DecisionRewardArtifactError(f"blank JSONL line at {line_number}")
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DecisionRewardArtifactError(
                f"invalid JSONL record at line {line_number}"
            ) from exc
        try:
            records.append(DecisionRewardRecord.from_dict(payload))
        except DecisionRewardArtifactError as exc:
            raise DecisionRewardArtifactError(
                f"invalid decision reward record at line {line_number}: {exc}"
            ) from exc
    return validate_decision_reward_records(records)
