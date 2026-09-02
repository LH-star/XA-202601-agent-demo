"""Semantic acceptance checks for the FP16 Ascend scene-model deployment."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


_SCENE_LABELS = ("air", "sea", "urban", "forest")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    values = np.exp(shifted)
    return values / values.sum()


def evaluate_scene_semantic_parity(
    bundle_path: str | Path,
    *,
    run: Callable[[np.ndarray], np.ndarray],
    strict_atol: float = 1e-5,
    strict_rtol: float = 1e-3,
    max_probability_delta: float = 0.01,
) -> dict[str, Any]:
    """Compare Ascend logits with fixed CPU ONNX references sample by sample.

    Default Ascend 310B4 conversion uses FP16 kernels for this graph's
    ``MaxPoolV3`` operator.  Strict tensor parity is retained as evidence, but
    acceptance is based on preserved class argmax, while bounded probability
    drift is reported separately.  The current Decision v1 consumes the scene
    label but not its confidence; a confidence warning must remain visible for
    any later policy that does consume it.
    """

    if strict_atol < 0 or strict_rtol < 0 or max_probability_delta < 0:
        raise ValueError("parity tolerances must be non-negative")
    source = Path(bundle_path)
    if not source.is_file():
        raise FileNotFoundError(f"scene parity bundle does not exist: {source}")
    with np.load(source, allow_pickle=False) as payload:
        inputs = np.asarray(payload["inputs"], dtype=np.float32)
        expected_logits = np.asarray(payload["expected_logits"], dtype=np.float32)
    if inputs.ndim != 5 or inputs.shape[1:] != (1, 1, 224, 224):
        raise ValueError(f"bundle inputs must have shape (N, 1, 1, 224, 224), got {inputs.shape}")
    if expected_logits.shape != (inputs.shape[0], 1, len(_SCENE_LABELS)):
        raise ValueError(
            "bundle expected_logits must have shape "
            f"({inputs.shape[0]}, 1, {len(_SCENE_LABELS)}), got {expected_logits.shape}"
        )
    if inputs.shape[0] == 0 or not np.isfinite(inputs).all() or not np.isfinite(expected_logits).all():
        raise ValueError("bundle tensors must be non-empty and finite")

    samples: list[dict[str, Any]] = []
    strict_passes = 0
    semantic_passes = 0
    confidence_drift_warnings = 0
    max_abs_error = 0.0
    max_probability_error = 0.0
    for index, (value, expected) in enumerate(zip(inputs, expected_logits)):
        actual = np.asarray(run(np.ascontiguousarray(value)), dtype=np.float32)
        if actual.shape != expected.shape:
            raise ValueError(
                f"Ascend output shape mismatch for sample {index}: expected {expected.shape}, got {actual.shape}"
            )
        if not np.isfinite(actual).all():
            raise ValueError(f"Ascend output for sample {index} contains NaN or Inf")
        difference = np.abs(actual - expected)
        sample_max_abs_error = float(np.max(difference))
        expected_probabilities = _softmax(expected[0])
        actual_probabilities = _softmax(actual[0])
        probability_delta = float(np.max(np.abs(actual_probabilities - expected_probabilities)))
        expected_index = int(np.argmax(expected_probabilities))
        actual_index = int(np.argmax(actual_probabilities))
        strict_match = bool(np.allclose(actual, expected, atol=strict_atol, rtol=strict_rtol))
        semantic_match = actual_index == expected_index
        probability_within_limit = probability_delta <= max_probability_delta
        strict_passes += int(strict_match)
        semantic_passes += int(semantic_match)
        confidence_drift_warnings += int(not probability_within_limit)
        max_abs_error = max(max_abs_error, sample_max_abs_error)
        max_probability_error = max(max_probability_error, probability_delta)
        samples.append(
            {
                "sample_index": index,
                "expected_scene": _SCENE_LABELS[expected_index],
                "actual_scene": _SCENE_LABELS[actual_index],
                "strict_tensor_match": strict_match,
                "semantic_match": semantic_match,
                "probability_within_limit": probability_within_limit,
                "max_abs_error": sample_max_abs_error,
                "max_probability_delta": probability_delta,
            }
        )

    sample_count = inputs.shape[0]
    strict_tensor_status = "PASS" if strict_passes == sample_count else "FAIL"
    semantic_status = "PASS" if semantic_passes == sample_count else "FAIL"
    confidence_drift_status = "PASS" if confidence_drift_warnings == 0 else "WARNING"
    acceptance_status = (
        "FAIL"
        if semantic_status == "FAIL"
        else "PASS" if confidence_drift_status == "PASS" else "PASS_WITH_WARNING"
    )
    return {
        "precision_policy": "default_force_fp16",
        "strict_tensor_status": strict_tensor_status,
        "semantic_status": semantic_status,
        "confidence_drift_status": confidence_drift_status,
        "acceptance_status": acceptance_status,
        "strict_tolerance": {"atol": strict_atol, "rtol": strict_rtol},
        "max_probability_delta_allowed": max_probability_delta,
        "summary": {
            "sample_count": sample_count,
            "strict_tensor_matches": strict_passes,
            "semantic_matches": semantic_passes,
            "confidence_drift_warnings": confidence_drift_warnings,
            "max_abs_error": max_abs_error,
            "max_probability_delta": max_probability_error,
        },
        "samples": samples,
    }
