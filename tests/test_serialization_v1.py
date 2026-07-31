import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pytest

from common.contracts_v1 import (
    IncrementalEvaluationResult,
    QualityLevel,
    SceneDescriptionResult,
    SceneLabel,
    SensorType,
)
from common.errors import ContractError
from common.serialization import dumps_json, to_dict


class SampleKind(str, Enum):
    VALUE = "value"


@dataclass(frozen=True)
class SampleContract:
    path: Path
    kind: SampleKind
    values: tuple[int, ...]
    scalar: np.integer


def test_to_dict_converts_supported_contract_values():
    result = to_dict(
        SampleContract(
            path=Path("artifacts/sample.png"),
            kind=SampleKind.VALUE,
            values=(1, 2),
            scalar=np.int64(3),
        )
    )

    assert result == {
        "path": str(Path("artifacts/sample.png")),
        "kind": "value",
        "values": [1, 2],
        "scalar": 3,
    }


def test_to_dict_rejects_ndarray():
    with pytest.raises(ContractError, match="ndarray"):
        to_dict({"image": np.zeros((2, 2), dtype=np.uint8)})


@pytest.mark.parametrize("key", [1, ""])
def test_to_dict_rejects_invalid_mapping_keys(key):
    with pytest.raises(ContractError, match="dictionary keys"):
        to_dict({key: 1.0})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_to_dict_rejects_non_finite_floats(value):
    with pytest.raises(ContractError, match="finite"):
        to_dict({"score": value})


def test_dumps_json_produces_standard_json():
    payload = dumps_json({"score": 0.5, "values": (1, 2)})

    assert json.loads(payload) == {"score": 0.5, "values": [1, 2]}


def test_incremental_evaluation_with_krr_above_one_serializes_as_standard_json():
    evaluation = IncrementalEvaluationResult(
        evaluation_id="eval-1",
        stage="round_1",
        base_model_version="det-ir-v1",
        candidate_model_version="det-ir-v2",
        method="replay",
        old_map_before=0.8,
        old_map_after=0.88,
        krr=1.1,
        new_map=0.6,
        update_time_ms=100.0,
        promoted=True,
        rejection_reason=None,
    )

    payload = dumps_json(evaluation)

    assert json.loads(payload)["krr"] == pytest.approx(1.1)


def test_scene_description_serializes_all_audit_fields_as_standard_json():
    result = SceneDescriptionResult(
        frame_id="ir_air_000001",
        trace_id="trace-1",
        scene_label=SceneLabel.AIR,
        sensor_type=SensorType.IR,
        scene_confidence=0.9,
        quality_level=QualityLevel.HIGH,
        blur_score=0.1,
        contrast_score=0.8,
        noise_score=0.2,
        brightness_score=0.7,
        weather="unknown",
        description=(
            "scene=air; sensor=IR; scene_confidence=0.900000; quality=high; "
            "blur=0.100000; contrast=0.800000; noise=0.200000; "
            "brightness=0.700000; weather=unknown"
        ),
        scene_model_version="scene-v1",
        quality_model_version="quality-v1",
    )

    payload = json.loads(dumps_json(result))

    assert payload["weather"] == "unknown"
    assert payload["scene_label"] == "air"
    assert payload["scene_model_version"] == "scene-v1"
    assert payload["quality_model_version"] == "quality-v1"


def test_json_allow_nan_false_is_the_final_guard():
    with pytest.raises(ValueError):
        json.dumps({"score": float("nan")}, allow_nan=False)
