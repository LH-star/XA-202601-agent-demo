import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pytest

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


def test_json_allow_nan_false_is_the_final_guard():
    with pytest.raises(ValueError):
        json.dumps({"score": float("nan")}, allow_nan=False)
