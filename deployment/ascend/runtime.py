"""Runtime-neutral lifecycle checks for one static Ascend OM model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common.errors import BackendUnavailable, RecoverableModelError
from deployment.ascend.acl_bindings import (
    AclBindings,
    AscendRunTiming,
    PythonAclBindings,
    TensorSpec,
)


class AscendRuntime:
    """Own one ACL initialization shared by all static OM sessions in a pipeline."""

    def __init__(self, *, bindings: AclBindings | None = None, device_id: int = 0) -> None:
        self.bindings: AclBindings = PythonAclBindings() if bindings is None else bindings
        self.device_id = device_id
        self._handle: object | None = None
        self._closed = False
        try:
            self._handle = self.bindings.initialize(device_id)
        except Exception as exc:
            self.close()
            if isinstance(exc, BackendUnavailable):
                raise
            raise BackendUnavailable(f"unable to initialize shared Ascend runtime: {exc}") from exc

    @property
    def handle(self) -> object:
        if self._closed or self._handle is None:
            raise BackendUnavailable("Ascend runtime is closed")
        return self._handle

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                self.bindings.finalize(handle)
            except Exception:
                pass


class AscendModelSession:
    """Own the ACL lifetime of one static single-input OM model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        bindings: AclBindings | None = None,
        device_id: int = 0,
        runtime: AscendRuntime | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if runtime is not None and bindings is not None and runtime.bindings is not bindings:
            raise ValueError("shared runtime and bindings must refer to the same object")
        self._runtime_owner = runtime
        self.bindings: AclBindings = runtime.bindings if runtime is not None else (PythonAclBindings() if bindings is None else bindings)
        self._runtime: object | None = None
        self._model: object | None = None
        self._input_specs: tuple[TensorSpec, ...] = ()
        self._output_specs: tuple[TensorSpec, ...] = ()
        self._closed = False
        self.last_timing: AscendRunTiming | None = None

        if not self.model_path.is_file():
            raise BackendUnavailable(f"Ascend OM model does not exist: {self.model_path}")
        try:
            self._runtime = runtime.handle if runtime is not None else self.bindings.initialize(device_id)
            self._model = self.bindings.load_model(self._runtime, self.model_path)
            self._input_specs = self.bindings.input_specs(self._model)
            self._output_specs = self.bindings.output_specs(self._model)
            self._validate_schema()
        except Exception as exc:
            self.close()
            if isinstance(exc, BackendUnavailable):
                raise
            raise BackendUnavailable(f"unable to initialize Ascend OM session: {exc}") from exc

    def __enter__(self) -> "AscendModelSession":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def _validate_schema(self) -> None:
        if len(self._input_specs) != 1:
            raise BackendUnavailable(
                f"Ascend OM session supports exactly one input, got {len(self._input_specs)}"
            )
        if not self._output_specs:
            raise BackendUnavailable("Ascend OM session requires at least one output")
        if self._input_specs[0].dtype != np.dtype(np.float32):
            raise BackendUnavailable("Ascend OM session supports float32 input only")
        for spec in (*self._input_specs, *self._output_specs):
            if not spec.name or not spec.shape or any(dimension <= 0 for dimension in spec.shape):
                raise BackendUnavailable("Ascend OM tensor schema must be named and static")
            if spec.dtype != np.dtype(np.float32):
                raise BackendUnavailable("Ascend OM session supports float32 tensors only")

    def run(self, value: np.ndarray) -> tuple[np.ndarray, ...]:
        """Validate and execute one exact float32 input without implicit conversion."""

        if self._closed or self._model is None:
            raise BackendUnavailable("Ascend OM session is closed")
        self._validate_input(value)
        try:
            outputs, timing = self.bindings.execute(self._model, value)
            self._validate_outputs(outputs)
            self.last_timing = timing
            return outputs
        except RecoverableModelError:
            raise
        except Exception as exc:
            raise RecoverableModelError(f"ascend_om_inference_failed: {exc}") from exc

    def _validate_input(self, value: object) -> None:
        if not isinstance(value, np.ndarray):
            raise ValueError("Ascend OM input must be a numpy.ndarray")
        spec = self._input_specs[0]
        if value.dtype != spec.dtype:
            raise ValueError(f"Ascend OM input dtype mismatch: expected {spec.dtype}, got {value.dtype}")
        if value.ndim != len(spec.shape):
            raise ValueError(
                f"Ascend OM input rank mismatch: expected {len(spec.shape)}, got {value.ndim}"
            )
        if tuple(value.shape) != spec.shape:
            raise ValueError(
                f"Ascend OM input shape mismatch: expected {spec.shape}, got {tuple(value.shape)}"
            )
        if not value.flags.c_contiguous:
            raise ValueError("Ascend OM input must be C-contiguous")
        if not np.isfinite(value).all():
            raise ValueError("Ascend OM input contains NaN or Inf")

    def _validate_outputs(self, outputs: tuple[np.ndarray, ...]) -> None:
        if len(outputs) != len(self._output_specs):
            raise RecoverableModelError(
                f"Ascend OM output count mismatch: expected {len(self._output_specs)}, got {len(outputs)}"
            )
        for index, (value, spec) in enumerate(zip(outputs, self._output_specs)):
            if not isinstance(value, np.ndarray):
                raise RecoverableModelError(f"Ascend OM output {index} is not a numpy.ndarray")
            if value.dtype != spec.dtype:
                raise RecoverableModelError(
                    f"Ascend OM output {index} dtype mismatch: expected {spec.dtype}, got {value.dtype}"
                )
            if tuple(value.shape) != spec.shape:
                raise RecoverableModelError(
                    f"Ascend OM output {index} shape mismatch: expected {spec.shape}, got {tuple(value.shape)}"
                )
            if not np.isfinite(value).all():
                raise RecoverableModelError(f"Ascend OM output {index} contains NaN or Inf")

    def close(self) -> None:
        """Release model and runtime exactly once, even after construction failure."""

        if self._closed:
            return
        self._closed = True
        model, runtime = self._model, self._runtime
        self._model = None
        self._runtime = None
        if model is not None:
            try:
                self.bindings.unload_model(model)
            except Exception:
                pass
        if runtime is not None and self._runtime_owner is None:
            try:
                self.bindings.finalize(runtime)
            except Exception:
                pass


__all__ = ["AclBindings", "AscendModelSession", "AscendRunTiming", "AscendRuntime", "PythonAclBindings", "TensorSpec"]
