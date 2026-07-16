"""Safe conversion of public contracts to standard JSON-compatible values."""

from __future__ import annotations

import json
import math
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from common.errors import ContractError


def to_dict(value: Any) -> Any:
    """Convert supported contract values without serializing image arrays."""
    if isinstance(value, np.ndarray):
        raise ContractError("ndarray values must not be serialized")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return to_dict(float(value))
    if isinstance(value, np.generic):
        return to_dict(value.item())
    if isinstance(value, Enum):
        return to_dict(value.value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_dict(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ContractError("dictionary keys must be non-empty strings")
            result[key] = to_dict(item)
        return result
    if isinstance(value, (tuple, list)):
        return [to_dict(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError("float values must be finite")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise ContractError(f"unsupported serialization type: {type(value).__name__}")


def dumps_json(value: Any, *, indent: int | None = None) -> str:
    """Encode a contract as standards-compliant JSON."""
    return json.dumps(to_dict(value), allow_nan=False, ensure_ascii=False, indent=indent)
