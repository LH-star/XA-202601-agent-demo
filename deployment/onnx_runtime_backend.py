"""CPU ONNX Runtime validation backend for model handoff artifacts."""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import onnxruntime as ort

from deployment.benchmark import Benchmark


class ONNXRuntimeBackend:
    """Run a single-input/single-output ONNX model on the CPU provider."""

    def __init__(self, model_path: str | Path):
        self.model_path = str(model_path)
        self.session = ort.InferenceSession(
            self.model_path,
            providers=["CPUExecutionProvider"],
        )

    def _get_environment(self) -> dict[str, Any]:
        return {
            "platform": platform.platform(),
            "python": sys.version,
            "onnxruntime": ort.__version__,
            "providers": self.session.get_providers(),
        }

    @staticmethod
    def _dynamic_axes(shape: list[Any]) -> list[int]:
        return [index for index, dimension in enumerate(shape) if not isinstance(dimension, int)]

    def get_inputs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": item.name,
                "shape": list(item.shape),
                "dtype": item.type,
                "dynamic_axes": self._dynamic_axes(list(item.shape)),
            }
            for item in self.session.get_inputs()
        ]

    def get_all_inputs(self) -> list[dict[str, Any]]:
        return [
            {"name": item.name, "shape": list(item.shape), "dtype": item.type}
            for item in self.session.get_inputs()
        ]

    def get_outputs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": item.name,
                "shape": list(item.shape),
                "dtype": item.type,
                "dynamic_axes": self._dynamic_axes(list(item.shape)),
            }
            for item in self.session.get_outputs()
        ]

    def get_all_outputs(self) -> list[dict[str, Any]]:
        return [
            {"name": item.name, "shape": list(item.shape), "dtype": item.type}
            for item in self.session.get_outputs()
        ]

    def _single_input(self):
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(
                f"Expected exactly 1 input, got {len(inputs)}. "
                "Contracts v1 validation supports single-input models only."
            )
        return inputs[0]

    @staticmethod
    def _numpy_dtype(onnx_dtype: str) -> np.dtype:
        mapping = {
            "tensor(float)": np.dtype(np.float32),
            "tensor(float16)": np.dtype(np.float16),
            "tensor(double)": np.dtype(np.float64),
            "tensor(int64)": np.dtype(np.int64),
            "tensor(int32)": np.dtype(np.int32),
            "tensor(uint8)": np.dtype(np.uint8),
        }
        return mapping.get(onnx_dtype, np.dtype(np.float32))

    def _create_dummy_input(self) -> tuple[str, np.ndarray]:
        """Create a finite smoke-test input when formal parity is not required."""
        input_info = self._single_input()
        shape = [dimension if isinstance(dimension, int) else 1 for dimension in input_info.shape]
        input_value = np.random.default_rng(20260705).standard_normal(shape)
        return input_info.name, input_value.astype(self._numpy_dtype(input_info.type))

    def run(self, input_value: np.ndarray) -> tuple[np.ndarray, ...]:
        """Run one caller-supplied finite input through the single-input model.

        Unlike :meth:`inference`, this method never manufactures a random input
        and never performs reference-artifact comparison.  It is the narrow
        runtime primitive used by typed scene/decision adapters.
        """
        input_info = self._single_input()
        value = np.asarray(input_value)
        expected_dtype = self._numpy_dtype(input_info.type)
        if value.dtype != expected_dtype:
            raise ValueError(
                f"runtime input dtype mismatch: expected {expected_dtype}, got {value.dtype}"
            )
        if value.ndim != len(input_info.shape):
            raise ValueError(
                f"runtime input rank mismatch: expected {len(input_info.shape)}, got {value.ndim}"
            )
        for index, (actual, expected) in enumerate(zip(value.shape, input_info.shape)):
            if isinstance(expected, int) and actual != expected:
                raise ValueError(
                    f"runtime input shape mismatch at axis {index}: expected {expected}, got {actual}"
                )
        if not np.isfinite(value).all():
            raise ValueError("runtime input contains NaN or Inf")
        try:
            outputs = tuple(np.asarray(output) for output in self.session.run(None, {input_info.name: value}))
        except Exception as exc:
            raise RuntimeError(f"onnxruntime inference failed: {exc}") from exc
        output_check = self._check_outputs(list(outputs))
        if output_check["status"] != "PASS":
            raise ValueError(output_check["reason"])
        return outputs

    def _load_reference_input(self, reference: Mapping[str, Any]) -> tuple[str, np.ndarray]:
        input_path = reference.get("input")
        if not input_path:
            raise ValueError("reference input path missing")
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"reference input not found: {path}")

        input_info = self._single_input()
        value = np.load(path, allow_pickle=False)
        expected_dtype = self._numpy_dtype(input_info.type)
        if value.dtype != expected_dtype:
            raise ValueError(
                f"reference input dtype mismatch: expected {expected_dtype}, got {value.dtype}"
            )
        if value.ndim != len(input_info.shape):
            raise ValueError(
                f"reference input rank mismatch: expected {len(input_info.shape)}, got {value.ndim}"
            )
        for index, (actual, expected) in enumerate(zip(value.shape, input_info.shape)):
            if isinstance(expected, int) and actual != expected:
                raise ValueError(
                    f"reference input shape mismatch at axis {index}: expected {expected}, got {actual}"
                )
        if not np.isfinite(value).all():
            raise ValueError("reference input contains NaN or Inf")
        return input_info.name, value

    @staticmethod
    def _not_compared(reason: str) -> dict[str, Any]:
        return {"status": "NOT_COMPARED", "reason": reason}

    @staticmethod
    def _comparison_failure(reason: str) -> dict[str, Any]:
        return {"status": "FAIL", "reason": reason}

    def inference(
        self,
        reference: Mapping[str, Any] | None = None,
        *,
        require_reference: bool = False,
    ) -> dict[str, Any]:
        """Run inference and, when supplied, compare against a fixed output.

        A successful formal handoff must pass `require_reference=True` with an
        enabled reference that supplies both an exact `.npy` input and output.
        Random data remains limited to toy/smoke execution.
        """
        try:
            reference_enabled = bool(reference and reference.get("enabled", False))
            if require_reference and not reference_enabled:
                return {
                    "status": "FAIL",
                    "compare": self._comparison_failure("reference artifacts required for formal model"),
                    "environment": self._get_environment(),
                }

            if reference_enabled:
                input_name, input_value = self._load_reference_input(reference)
            else:
                input_name, input_value = self._create_dummy_input()

            started = time.perf_counter()
            outputs = self.session.run(None, {input_name: input_value})
            elapsed_ms = (time.perf_counter() - started) * 1000
            output_check = self._check_outputs(outputs)
            if output_check["status"] != "PASS":
                return {
                    "status": "FAIL",
                    "time_ms": round(elapsed_ms, 3),
                    "output_check": output_check,
                    "output_count": len(outputs),
                    "compare": self._comparison_failure("output check failed"),
                    "environment": self._get_environment(),
                }

            compare = self._compare_reference(outputs, reference, require_reference=require_reference)
            return {
                "status": "PASS" if compare["status"] != "FAIL" else "FAIL",
                "time_ms": round(elapsed_ms, 3),
                "output_check": output_check,
                "compare": compare,
                "output_count": len(outputs),
                "environment": self._get_environment(),
            }
        except Exception as exc:
            return {
                "status": "FAIL",
                "error": str(exc),
                "compare": self._comparison_failure(str(exc)),
                "environment": self._get_environment(),
            }

    @staticmethod
    def _check_outputs(outputs: list[Any]) -> dict[str, str]:
        for index, output in enumerate(outputs):
            if not np.isfinite(np.asarray(output)).all():
                return {"status": "FAIL", "reason": f"output {index} contains NaN or Inf"}
        return {"status": "PASS", "reason": "all outputs are finite"}

    def _compare_reference(
        self,
        outputs: list[Any],
        reference: Mapping[str, Any] | None,
        *,
        require_reference: bool,
    ) -> dict[str, Any]:
        if not reference or not reference.get("enabled", False):
            return (
                self._comparison_failure("reference artifacts required for formal model")
                if require_reference
                else self._not_compared("reference comparison disabled")
            )

        output_path = reference.get("output")
        if not output_path:
            return self._comparison_failure("reference output path missing")
        path = Path(output_path)
        if not path.is_file():
            return self._comparison_failure(f"reference output not found: {path}")

        try:
            expected = np.load(path, allow_pickle=False)
            actual = np.asarray(outputs[0])
            if actual.shape != expected.shape:
                return self._comparison_failure(
                    f"reference output shape mismatch: expected {expected.shape}, got {actual.shape}"
                )
            if not np.isfinite(expected).all():
                return self._comparison_failure("reference output contains NaN or Inf")
            atol = float(reference.get("atol", 1e-5))
            rtol = float(reference.get("rtol", 1e-3))
            difference = np.abs(actual - expected)
            max_abs_error = float(np.max(difference))
            max_rel_error = float(np.max(difference / (np.abs(expected) + 1e-10)))
            if np.allclose(actual, expected, atol=atol, rtol=rtol):
                return {
                    "status": "PASS",
                    "atol": atol,
                    "rtol": rtol,
                    "max_abs_error": max_abs_error,
                    "max_rel_error": max_rel_error,
                }
            return {
                "status": "FAIL",
                "reason": "output mismatch",
                "atol": atol,
                "rtol": rtol,
                "max_abs_error": max_abs_error,
                "max_rel_error": max_rel_error,
            }
        except Exception as exc:
            return self._comparison_failure(str(exc))

    def benchmark(self, warmup: int = 10, repeat: int = 100) -> dict[str, Any]:
        return Benchmark(session=self.session, warmup=warmup, repeat=repeat).run()
