"""Small, lazy-loaded boundary around the AscendCL Python API.

The rest of the project uses :class:`AclBindings` and therefore remains
importable on Windows and ordinary CPU hosts where CANN is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import importlib
import time
from typing import Any, Protocol

import numpy as np

from common.errors import BackendUnavailable


ACL_SUCCESS = 0
ACL_DEVICE = 0
ACL_HOST = 1
ACL_MEM_MALLOC_NORMAL_ONLY = 2
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_DEVICE = 3


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """One static OM tensor exposed through the deployment boundary."""

    name: str
    shape: tuple[int, ...]
    dtype: np.dtype[Any]


@dataclass(frozen=True, slots=True)
class AscendRunTiming:
    """Host-side elapsed durations for one ACL invocation, in milliseconds."""

    h2d_ms: float
    execute_ms: float
    d2h_ms: float
    total_ms: float


class AclBindings(Protocol):
    """Minimal model/session operations needed by the portable runtime."""

    def initialize(self, device_id: int) -> object: ...

    def finalize(self, runtime: object) -> None: ...

    def load_model(self, runtime: object, path: Path) -> object: ...

    def unload_model(self, model: object) -> None: ...

    def input_specs(self, model: object) -> tuple[TensorSpec, ...]: ...

    def output_specs(self, model: object) -> tuple[TensorSpec, ...]: ...

    def execute(
        self, model: object, value: np.ndarray
    ) -> tuple[tuple[np.ndarray, ...], AscendRunTiming]: ...


@dataclass(slots=True)
class _AclRuntime:
    device_id: int
    context: object


@dataclass(slots=True)
class _AclModel:
    model_id: object
    desc: object
    copy_policy: int
    input_dataset: object | None = None
    output_dataset: object | None = None
    input_size: int | None = None
    model_unloaded: bool = False
    desc_destroyed: bool = False
    unloaded: bool = False


class PythonAclBindings:
    """Concrete AscendCL adapter for static, single-input float32 OM models."""

    def __init__(self) -> None:
        try:
            self._acl = importlib.import_module("acl")
        except ImportError as exc:
            raise BackendUnavailable(
                "Ascend ACL Python module is unavailable; source CANN set_env.sh first"
            ) from exc

    @staticmethod
    def _resource(operation: str, function: Any, *args: object) -> object:
        """Call an ACL getter/allocator whose successful value may be an integer."""

        try:
            result = function(*args)
        except BackendUnavailable:
            raise
        except Exception as exc:
            raise BackendUnavailable(f"{operation} raised {type(exc).__name__}: {exc}") from exc
        if isinstance(result, tuple):
            if not result or not isinstance(result[-1], int):
                raise BackendUnavailable(f"{operation} returned an invalid ACL result: {result!r}")
            if result[-1] != ACL_SUCCESS:
                raise BackendUnavailable(f"{operation} failed with ACL status {result[-1]}")
            values = result[:-1]
            if not values:
                raise BackendUnavailable(f"{operation} returned no ACL resource")
            return values[0] if len(values) == 1 else values
        if result is None:
            raise BackendUnavailable(f"{operation} returned no ACL resource")
        return result

    @staticmethod
    def _status(operation: str, function: Any, *args: object) -> None:
        """Call an ACL mutator which reports success with status code zero."""

        try:
            result = function(*args)
        except Exception as exc:
            raise BackendUnavailable(f"{operation} raised {type(exc).__name__}: {exc}") from exc
        status = result[-1] if isinstance(result, tuple) and result else result
        if not isinstance(status, int):
            raise BackendUnavailable(f"{operation} returned an invalid ACL status: {status!r}")
        if status != ACL_SUCCESS:
            raise BackendUnavailable(f"{operation} failed with ACL status {status}")

    def initialize(self, device_id: int) -> object:
        runtime: _AclRuntime | None = None
        initialized = False
        device_set = False
        try:
            self._status("acl.init", self._acl.init)
            initialized = True
            self._status("acl.rt.set_device", self._acl.rt.set_device, device_id)
            device_set = True
            context = self._resource("acl.rt.create_context", self._acl.rt.create_context, device_id)
            self._status("acl.rt.set_context", self._acl.rt.set_context, context)
            runtime = _AclRuntime(device_id=device_id, context=context)
            return runtime
        except Exception:
            if runtime is not None:
                self._safe_call(self._acl.rt.destroy_context, runtime.context)
            if device_set:
                self._safe_call(self._acl.rt.reset_device, device_id)
            if initialized:
                self._safe_call(self._acl.finalize)
            raise

    def finalize(self, runtime: object) -> None:
        if not isinstance(runtime, _AclRuntime):
            raise BackendUnavailable("invalid Ascend runtime handle")
        errors: list[str] = []
        for operation, function, args in (
            ("acl.rt.destroy_context", self._acl.rt.destroy_context, (runtime.context,)),
            ("acl.rt.reset_device", self._acl.rt.reset_device, (runtime.device_id,)),
            ("acl.finalize", self._acl.finalize, ()),
        ):
            try:
                self._status(operation, function, *args)
            except BackendUnavailable as exc:
                errors.append(str(exc))
        if errors:
            raise BackendUnavailable("; ".join(errors))

    def load_model(self, runtime: object, path: Path) -> object:
        if not isinstance(runtime, _AclRuntime):
            raise BackendUnavailable("invalid Ascend runtime handle")
        model_id: object | None = None
        desc: object | None = None
        try:
            self._status("acl.rt.set_context", self._acl.rt.set_context, runtime.context)
            model_id = self._resource("acl.mdl.load_from_file", self._acl.mdl.load_from_file, str(path))
            desc = self._resource("acl.mdl.create_desc", self._acl.mdl.create_desc)
            self._status("acl.mdl.get_desc", self._acl.mdl.get_desc, desc, model_id)
            run_mode = self._resource("acl.rt.get_run_mode", self._acl.rt.get_run_mode)
            copy_policy = (
                ACL_MEMCPY_HOST_TO_DEVICE if run_mode == ACL_HOST else ACL_MEMCPY_DEVICE_TO_DEVICE
            )
            return _AclModel(model_id=model_id, desc=desc, copy_policy=copy_policy)
        except Exception:
            if desc is not None:
                self._safe_call(self._acl.mdl.destroy_desc, desc)
            if model_id is not None:
                self._safe_call(self._acl.mdl.unload, model_id)
            raise

    def unload_model(self, model: object) -> None:
        if not isinstance(model, _AclModel):
            raise BackendUnavailable("invalid Ascend model handle")
        if model.unloaded:
            return
        dataset_errors: list[str] = []
        for field in ("input_dataset", "output_dataset"):
            dataset = getattr(model, field)
            if dataset is None:
                continue
            try:
                self._destroy_dataset(dataset, free_device_memory=True)
            except BackendUnavailable as exc:
                dataset_errors.append(str(exc))
            else:
                setattr(model, field, None)
        if dataset_errors:
            raise BackendUnavailable("; ".join(dataset_errors))
        model.input_size = None
        errors: list[str] = []
        if not model.model_unloaded:
            try:
                self._status("acl.mdl.unload", self._acl.mdl.unload, model.model_id)
                model.model_unloaded = True
            except BackendUnavailable as exc:
                errors.append(str(exc))
        if not model.desc_destroyed:
            try:
                self._status("acl.mdl.destroy_desc", self._acl.mdl.destroy_desc, model.desc)
                model.desc_destroyed = True
            except BackendUnavailable as exc:
                errors.append(str(exc))
        if errors:
            raise BackendUnavailable("; ".join(errors))
        model.unloaded = True

    def input_specs(self, model: object) -> tuple[TensorSpec, ...]:
        return self._specs(model, kind="input")

    def output_specs(self, model: object) -> tuple[TensorSpec, ...]:
        return self._specs(model, kind="output")

    def _specs(self, model: object, *, kind: str) -> tuple[TensorSpec, ...]:
        if not isinstance(model, _AclModel):
            raise BackendUnavailable("invalid Ascend model handle")
        module = self._acl.mdl
        count = self._resource(f"acl.mdl.get_num_{kind}s", getattr(module, f"get_num_{kind}s"), model.desc)
        if not isinstance(count, int) or count < 1:
            raise BackendUnavailable(f"ACL model has no {kind} tensors")
        specs: list[TensorSpec] = []
        for index in range(count):
            dims = self._resource(
                f"acl.mdl.get_{kind}_dims", getattr(module, f"get_{kind}_dims"), model.desc, index
            )
            if not isinstance(dims, dict) or not isinstance(dims.get("dims"), (list, tuple)):
                raise BackendUnavailable(f"ACL model {kind} {index} has invalid dimensions")
            shape = tuple(int(item) for item in dims["dims"])
            if not shape or any(item <= 0 for item in shape):
                raise BackendUnavailable(f"ACL model {kind} {index} must have static positive dimensions")
            dtype_code = self._resource(
                f"acl.mdl.get_{kind}_data_type",
                getattr(module, f"get_{kind}_data_type"),
                model.desc,
                index,
            )
            float_code = getattr(self._acl, "ACL_FLOAT", 0)
            if dtype_code != float_code:
                raise BackendUnavailable(
                    f"ACL model {kind} {index} dtype {dtype_code!r} is unsupported; only float32 is supported"
                )
            name_function = getattr(module, f"get_{kind}_name_by_index", None)
            raw_name = self._resource(
                f"acl.mdl.get_{kind}_name_by_index", name_function, model.desc, index
            ) if name_function is not None else None
            name = str(raw_name) if raw_name else f"{kind}_{index}"
            specs.append(TensorSpec(name=name, shape=shape, dtype=np.dtype(np.float32)))
        return tuple(specs)

    def execute(
        self, model: object, value: np.ndarray
    ) -> tuple[tuple[np.ndarray, ...], AscendRunTiming]:
        """Execute one frame; calls for a model must be serialized.

        The cached ACL datasets belong to one model and are intentionally not
        synchronized for concurrent use.
        """

        if not isinstance(model, _AclModel):
            raise BackendUnavailable("invalid Ascend model handle")
        if model.unloaded:
            raise BackendUnavailable("Ascend model is unloaded")
        started = time.perf_counter()
        input_dataset = self._ensure_input_dataset(model, value.nbytes)
        output_dataset = self._ensure_output_dataset(model)

        h2d_started = time.perf_counter()
        self._copy_input(model, input_dataset, value)
        h2d_ms = (time.perf_counter() - h2d_started) * 1000.0

        execute_started = time.perf_counter()
        self._status("acl.mdl.execute", self._acl.mdl.execute, model.model_id, input_dataset, output_dataset)
        execute_ms = (time.perf_counter() - execute_started) * 1000.0

        d2h_started = time.perf_counter()
        outputs = self._copy_outputs(model, output_dataset)
        d2h_ms = (time.perf_counter() - d2h_started) * 1000.0
        total_ms = (time.perf_counter() - started) * 1000.0
        # ACL uses the same run-mode-dependent copy policy for input and output.
        return outputs, AscendRunTiming(h2d_ms, execute_ms, d2h_ms, total_ms)

    def _ensure_input_dataset(self, model: _AclModel, size: int) -> object:
        expected_size = model.input_size
        if expected_size is None:
            expected_size = self._resource(
                "acl.mdl.get_input_size_by_index", self._acl.mdl.get_input_size_by_index, model.desc, 0
            )
            model.input_size = expected_size
        if expected_size != size:
            raise BackendUnavailable(
                f"ACL input byte-size mismatch: model expects {expected_size}, got {size}"
            )
        if model.input_dataset is None:
            model.input_dataset = self._create_input_dataset(model, expected_size)
        return model.input_dataset

    def _create_input_dataset(self, model: _AclModel, size: int) -> object:
        dataset = self._resource("acl.mdl.create_dataset", self._acl.mdl.create_dataset)
        device_ptr: object | None = None
        buffer: object | None = None
        try:
            device_ptr = self._resource(
                "acl.rt.malloc", self._acl.rt.malloc, size, ACL_MEM_MALLOC_NORMAL_ONLY
            )
            buffer = self._resource("acl.create_data_buffer", self._acl.create_data_buffer, device_ptr, size)
            self._status("acl.mdl.add_dataset_buffer", self._acl.mdl.add_dataset_buffer, dataset, buffer)
            return dataset
        except Exception:
            if buffer is not None:
                self._safe_call(self._acl.destroy_data_buffer, buffer)
            if device_ptr is not None:
                self._safe_call(self._acl.rt.free, device_ptr)
            self._safe_call(self._acl.mdl.destroy_dataset, dataset)
            raise

    def _copy_input(self, model: _AclModel, dataset: object, value: np.ndarray) -> None:
        buffer = self._resource("acl.mdl.get_dataset_buffer", self._acl.mdl.get_dataset_buffer, dataset, 0)
        device_ptr = self._resource("acl.get_data_buffer_addr", self._acl.get_data_buffer_addr, buffer)
        host_ptr, _keepalive = self._host_pointer(value)
        self._status(
            "acl.rt.memcpy(input)",
            self._acl.rt.memcpy,
            device_ptr,
            value.nbytes,
            host_ptr,
            value.nbytes,
            model.copy_policy,
        )

    def _ensure_output_dataset(self, model: _AclModel) -> object:
        if model.output_dataset is None:
            model.output_dataset = self._create_output_dataset(model)
        return model.output_dataset

    def _create_output_dataset(self, model: _AclModel) -> object:
        specs = self.output_specs(model)
        dataset = self._resource("acl.mdl.create_dataset", self._acl.mdl.create_dataset)
        device_ptr: object | None = None
        buffer: object | None = None
        try:
            for index, _spec in enumerate(specs):
                size = self._resource(
                    "acl.mdl.get_output_size_by_index",
                    self._acl.mdl.get_output_size_by_index,
                    model.desc,
                    index,
                )
                device_ptr = self._resource(
                    "acl.rt.malloc", self._acl.rt.malloc, size, ACL_MEM_MALLOC_NORMAL_ONLY
                )
                buffer = self._resource(
                    "acl.create_data_buffer", self._acl.create_data_buffer, device_ptr, size
                )
                self._status("acl.mdl.add_dataset_buffer", self._acl.mdl.add_dataset_buffer, dataset, buffer)
                device_ptr = None
                buffer = None
            return dataset
        except Exception:
            if buffer is not None:
                self._safe_call(self._acl.destroy_data_buffer, buffer)
            if device_ptr is not None:
                self._safe_call(self._acl.rt.free, device_ptr)
            self._destroy_dataset(dataset, free_device_memory=True)
            raise

    def _copy_outputs(self, model: _AclModel, dataset: object) -> tuple[np.ndarray, ...]:
        outputs: list[np.ndarray] = []
        for index, spec in enumerate(self.output_specs(model)):
            buffer = self._resource(
                "acl.mdl.get_dataset_buffer", self._acl.mdl.get_dataset_buffer, dataset, index
            )
            device_ptr = self._resource("acl.get_data_buffer_addr", self._acl.get_data_buffer_addr, buffer)
            size = self._resource("acl.get_data_buffer_size", self._acl.get_data_buffer_size, buffer)
            value = np.zeros(spec.shape, dtype=spec.dtype)
            host_ptr, keepalive = self._host_pointer(value)
            self._status(
                "acl.rt.memcpy(output)",
                self._acl.rt.memcpy,
                host_ptr,
                value.nbytes,
                device_ptr,
                size,
                model.copy_policy,
            )
            if isinstance(keepalive, bytes):
                value = np.frombuffer(keepalive, dtype=spec.dtype).reshape(spec.shape).copy()
            outputs.append(value)
        return tuple(outputs)

    def _host_pointer(self, value: np.ndarray) -> tuple[object, object]:
        if hasattr(self._acl.util, "bytes_to_ptr"):
            payload = value.tobytes()
            return self._acl.util.bytes_to_ptr(payload), payload
        return self._acl.util.numpy_to_ptr(value), value

    def _destroy_dataset(self, dataset: object | None, *, free_device_memory: bool) -> None:
        if dataset is None:
            return
        try:
            count = self._resource("acl.mdl.get_dataset_num_buffers", self._acl.mdl.get_dataset_num_buffers, dataset)
            if not isinstance(count, int):
                return
            for index in range(count):
                buffer = self._resource(
                    "acl.mdl.get_dataset_buffer", self._acl.mdl.get_dataset_buffer, dataset, index
                )
                if buffer is None:
                    continue
                if free_device_memory:
                    pointer = self._resource("acl.get_data_buffer_addr", self._acl.get_data_buffer_addr, buffer)
                    if pointer is not None:
                        self._safe_call(self._acl.rt.free, pointer)
                self._safe_call(self._acl.destroy_data_buffer, buffer)
        finally:
            self._safe_call(self._acl.mdl.destroy_dataset, dataset)

    @staticmethod
    def _safe_call(function: Any, *args: object) -> None:
        try:
            function(*args)
        except Exception:
            pass
