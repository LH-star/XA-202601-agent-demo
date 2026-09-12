from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common.errors import BackendUnavailable, RecoverableModelError


def test_acl_binding_distinguishes_status_codes_from_integer_resources() -> None:
    from deployment.ascend.acl_bindings import PythonAclBindings

    assert PythonAclBindings._resource("tensor count", lambda: 1) == 1
    PythonAclBindings._status("success", lambda: 0)
    with pytest.raises(BackendUnavailable, match="ACL status 1"):
        PythonAclBindings._status("failure", lambda: 1)


def test_python_acl_binding_reuses_static_datasets_until_model_unload() -> None:
    from deployment.ascend.acl_bindings import (
        ACL_MEMCPY_HOST_TO_DEVICE,
        PythonAclBindings,
        TensorSpec,
        _AclModel,
    )

    class Dataset:
        def __init__(self) -> None:
            self.buffers: list[object] = []

    class Buffer:
        def __init__(self, pointer: str, size: int) -> None:
            self.pointer = pointer
            self.size = size

    class FakeAcl:
        ACL_FLOAT = 0

        def __init__(self) -> None:
            self.calls: list[str] = []
            self.memory: dict[str, bytearray] = {}
            self.next_pointer = 0
            self.rt = self.Runtime(self)
            self.mdl = self.Model(self)
            self.util = self.Util()

        class Runtime:
            def __init__(self, parent: "FakeAcl") -> None:
                self.parent = parent

            def malloc(self, size: int, _policy: int) -> str:
                pointer = f"device-{self.parent.next_pointer}"
                self.parent.next_pointer += 1
                self.parent.calls.append("malloc")
                self.parent.memory[pointer] = bytearray(size)
                return pointer

            def free(self, pointer: str) -> int:
                self.parent.calls.append("free")
                self.parent.memory.pop(pointer, None)
                return 0

            def memcpy(self, destination: object, size: int, source: object, _source_size: int, _kind: int) -> int:
                self.parent.calls.append("memcpy")
                if isinstance(destination, str):
                    self.parent.memory[destination][:size] = np.asarray(source).tobytes()[:size]
                else:
                    destination.view(np.uint8)[:size] = np.frombuffer(
                        self.parent.memory[str(source)][:size], dtype=np.uint8
                    )
                return 0

        class Model:
            def __init__(self, parent: "FakeAcl") -> None:
                self.parent = parent

            def create_dataset(self) -> Dataset:
                self.parent.calls.append("create_dataset")
                return Dataset()

            def add_dataset_buffer(self, dataset: Dataset, buffer: Buffer) -> int:
                dataset.buffers.append(buffer)
                self.parent.calls.append("add_dataset_buffer")
                return 0

            def get_input_size_by_index(self, _desc: object, _index: int) -> int:
                return 8

            def get_output_size_by_index(self, _desc: object, _index: int) -> int:
                return 8

            def execute(self, _model_id: object, inputs: Dataset, outputs: Dataset) -> int:
                self.parent.calls.append("execute")
                source = np.frombuffer(
                    self.parent.memory[inputs.buffers[0].pointer], dtype=np.float32
                ).reshape(1, 2)
                self.parent.memory[outputs.buffers[0].pointer][:] = np.asarray(
                    source + np.asarray([[1.0, 2.0]], dtype=np.float32), dtype=np.float32
                ).tobytes()
                return 0

            def get_dataset_buffer(self, dataset: Dataset, index: int) -> Buffer:
                return dataset.buffers[index]

            def get_dataset_num_buffers(self, dataset: Dataset) -> int:
                return len(dataset.buffers)

            def destroy_dataset(self, _dataset: Dataset) -> int:
                self.parent.calls.append("destroy_dataset")
                return 0

            def unload(self, _model_id: object) -> int:
                self.parent.calls.append("unload")
                return 0

            def destroy_desc(self, _desc: object) -> int:
                self.parent.calls.append("destroy_desc")
                return 0

        class Util:
            @staticmethod
            def numpy_to_ptr(value: np.ndarray) -> np.ndarray:
                return value

        def create_data_buffer(self, pointer: str, size: int) -> Buffer:
            self.calls.append("create_data_buffer")
            return Buffer(pointer, size)

        def destroy_data_buffer(self, _buffer: Buffer) -> int:
            self.calls.append("destroy_data_buffer")
            return 0

        @staticmethod
        def get_data_buffer_addr(buffer: Buffer) -> str:
            return buffer.pointer

        @staticmethod
        def get_data_buffer_size(buffer: Buffer) -> int:
            return buffer.size

    bindings = object.__new__(PythonAclBindings)
    bindings._acl = FakeAcl()
    bindings.output_specs = lambda _model: (TensorSpec("output", (1, 2), np.dtype(np.float32)),)
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)

    first, _ = bindings.execute(model, np.zeros((1, 2), dtype=np.float32))
    second, _ = bindings.execute(model, np.ones((1, 2), dtype=np.float32))

    np.testing.assert_array_equal(first[0], [[1.0, 2.0]])
    np.testing.assert_array_equal(second[0], [[2.0, 3.0]])
    assert bindings._acl.calls.count("create_dataset") == 2
    assert bindings._acl.calls.count("malloc") == 2
    assert bindings._acl.calls.count("execute") == 2

    bindings.unload_model(model)

    assert bindings._acl.calls.count("free") == 2
    assert bindings._acl.calls.count("destroy_dataset") == 2


class InjectedFailure(RuntimeError):
    pass


class FakePythonAcl:
    ACL_FLOAT = 0

    class Dataset:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.buffers: list[FakePythonAcl.Buffer] = []

    class Buffer:
        def __init__(self, pointer: str, size: int) -> None:
            self.pointer = pointer
            self.size = size

    def __init__(
        self,
        *,
        output_count: int = 1,
        fail_at: str | None = None,
        fail_dataset_count_once: bool = False,
    ) -> None:
        self.output_count = output_count
        self.fail_at = fail_at
        self.fail_dataset_count_once = fail_dataset_count_once
        self.calls: list[str] = []
        self.memory: dict[str, bytearray] = {}
        self.live_buffers: set[FakePythonAcl.Buffer] = set()
        self.next_pointer = 0
        self.dataset_count = 0
        self.rt = self.Runtime(self)
        self.mdl = self.Model(self)
        self.util = self.Util()

    def _fail(self, operation: str) -> None:
        if self.fail_at == operation:
            raise InjectedFailure(f"{operation} failed")

    class Runtime:
        def __init__(self, parent: "FakePythonAcl") -> None:
            self.parent = parent

        def malloc(self, size: int, _policy: int) -> str:
            self.parent._fail("malloc")
            pointer = f"device-{self.parent.next_pointer}"
            self.parent.next_pointer += 1
            self.parent.calls.append("malloc")
            self.parent.memory[pointer] = bytearray(size)
            return pointer

        def free(self, pointer: str) -> int:
            self.parent.calls.append(f"free:{pointer}")
            self.parent.memory.pop(pointer, None)
            return 0

        def memcpy(
            self,
            destination: object,
            size: int,
            source: object,
            _source_size: int,
            _kind: int,
        ) -> int:
            operation = "input_copy" if isinstance(destination, str) else "output_copy"
            self.parent._fail(operation)
            self.parent.calls.append(operation)
            if isinstance(destination, str):
                self.parent.memory[destination][:size] = np.asarray(source).tobytes()[:size]
            else:
                destination.view(np.uint8)[:size] = np.frombuffer(
                    self.parent.memory[str(source)][:size], dtype=np.uint8
                )
            return 0

    class Model:
        def __init__(self, parent: "FakePythonAcl") -> None:
            self.parent = parent

        def create_dataset(self) -> "FakePythonAcl.Dataset":
            kind = "input" if self.parent.dataset_count % 2 == 0 else "output"
            self.parent.dataset_count += 1
            dataset = FakePythonAcl.Dataset(kind)
            self.parent.calls.append(f"create_dataset:{kind}")
            return dataset

        def add_dataset_buffer(
            self, dataset: "FakePythonAcl.Dataset", buffer: "FakePythonAcl.Buffer"
        ) -> int:
            operation = f"{dataset.kind}_add_{len(dataset.buffers)}"
            self.parent.calls.append(operation)
            # A failed ACL add leaves the just-created buffer detached from the dataset.
            self.parent._fail(operation)
            dataset.buffers.append(buffer)
            return 0

        def get_input_size_by_index(self, _desc: object, _index: int) -> int:
            return 8

        def get_output_size_by_index(self, _desc: object, _index: int) -> int:
            return 8

        def execute(
            self,
            _model_id: object,
            inputs: "FakePythonAcl.Dataset",
            outputs: "FakePythonAcl.Dataset",
        ) -> int:
            self.parent._fail("execute")
            self.parent.calls.append("execute")
            source = np.frombuffer(
                self.parent.memory[inputs.buffers[0].pointer], dtype=np.float32
            ).reshape(1, 2)
            for buffer in outputs.buffers:
                self.parent.memory[buffer.pointer][:] = np.asarray(
                    source + np.asarray([[1.0, 2.0]], dtype=np.float32), dtype=np.float32
                ).tobytes()
            return 0

        def get_dataset_buffer(
            self, dataset: "FakePythonAcl.Dataset", index: int
        ) -> "FakePythonAcl.Buffer":
            return dataset.buffers[index]

        def get_dataset_num_buffers(self, dataset: "FakePythonAcl.Dataset") -> int:
            if self.parent.fail_dataset_count_once:
                self.parent.fail_dataset_count_once = False
                raise InjectedFailure("dataset_count failed")
            return len(dataset.buffers)

        def destroy_dataset(self, _dataset: "FakePythonAcl.Dataset") -> int:
            self.parent.calls.append("destroy_dataset")
            return 0

        def unload(self, _model_id: object) -> int:
            self.parent.calls.append("unload")
            return 0

        def destroy_desc(self, _desc: object) -> int:
            self.parent.calls.append("destroy_desc")
            return 0

    class Util:
        @staticmethod
        def numpy_to_ptr(value: np.ndarray) -> np.ndarray:
            return value

    def create_data_buffer(self, pointer: str, size: int) -> "FakePythonAcl.Buffer":
        self._fail("create_data_buffer")
        self.calls.append("create_data_buffer")
        buffer = self.Buffer(pointer, size)
        self.live_buffers.add(buffer)
        return buffer

    def destroy_data_buffer(self, buffer: "FakePythonAcl.Buffer") -> int:
        self.calls.append("destroy_data_buffer")
        self.live_buffers.discard(buffer)
        return 0

    @staticmethod
    def get_data_buffer_addr(buffer: "FakePythonAcl.Buffer") -> str:
        return buffer.pointer

    @staticmethod
    def get_data_buffer_size(buffer: "FakePythonAcl.Buffer") -> int:
        return buffer.size


def _python_acl_bindings_with_fake_acl(
    *, output_count: int = 1, fail_at: str | None = None, fail_dataset_count_once: bool = False
) -> tuple[object, FakePythonAcl]:
    from deployment.ascend.acl_bindings import PythonAclBindings, TensorSpec

    fake_acl = FakePythonAcl(
        output_count=output_count,
        fail_at=fail_at,
        fail_dataset_count_once=fail_dataset_count_once,
    )
    bindings = object.__new__(PythonAclBindings)
    bindings._acl = fake_acl
    bindings.output_specs = lambda _model: tuple(
        TensorSpec(f"output_{index}", (1, 2), np.dtype(np.float32))
        for index in range(output_count)
    )
    return bindings, fake_acl


def test_python_acl_binding_frees_detached_output_buffer_when_add_fails() -> None:
    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, PythonAclBindings, _AclModel

    bindings, fake_acl = _python_acl_bindings_with_fake_acl(output_count=2, fail_at="output_add_1")
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)

    with pytest.raises(BackendUnavailable, match="output_add_1"):
        bindings.execute(model, np.zeros((1, 2), dtype=np.float32))
    bindings.unload_model(model)

    assert fake_acl.memory == {}
    assert fake_acl.live_buffers == set()
    assert model.input_dataset is None
    assert model.output_dataset is None


@pytest.mark.parametrize("failure", ("input_add_0", "input_copy", "execute", "output_copy"))
def test_python_acl_binding_releases_all_device_resources_after_input_or_execution_failure(
    failure: str,
) -> None:
    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, _AclModel

    bindings, fake_acl = _python_acl_bindings_with_fake_acl(fail_at=failure)
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)

    with pytest.raises(BackendUnavailable, match=failure):
        bindings.execute(model, np.zeros((1, 2), dtype=np.float32))
    bindings.unload_model(model)

    assert fake_acl.memory == {}
    assert fake_acl.live_buffers == set()


def test_python_acl_binding_keeps_models_and_datasets_isolated() -> None:
    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, _AclModel

    bindings, fake_acl = _python_acl_bindings_with_fake_acl()
    first_model = _AclModel(model_id="first", desc="first-desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)
    second_model = _AclModel(model_id="second", desc="second-desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)

    first, _ = bindings.execute(first_model, np.zeros((1, 2), dtype=np.float32))
    second, _ = bindings.execute(second_model, np.ones((1, 2), dtype=np.float32))
    first_input = first_model.input_dataset
    second_input = second_model.input_dataset
    first_output = first_model.output_dataset
    second_output = second_model.output_dataset

    assert first_input is not second_input
    assert first_output is not second_output
    bindings.unload_model(first_model)
    assert first_model.input_dataset is None
    assert second_model.input_dataset is second_input
    assert second_model.output_dataset is second_output
    np.testing.assert_array_equal(second[0], [[2.0, 3.0]])
    bindings.unload_model(second_model)
    assert fake_acl.memory == {}


def test_python_acl_binding_returns_fresh_output_arrays_for_each_serial_frame() -> None:
    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, _AclModel

    bindings, _fake_acl = _python_acl_bindings_with_fake_acl()
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)

    first, _ = bindings.execute(model, np.zeros((1, 2), dtype=np.float32))
    second, _ = bindings.execute(model, np.ones((1, 2), dtype=np.float32))

    assert first[0] is not second[0]
    np.testing.assert_array_equal(first[0], [[1.0, 2.0]])
    np.testing.assert_array_equal(second[0], [[2.0, 3.0]])
    bindings.unload_model(model)


def test_python_acl_binding_documents_serial_only_shared_dataset_reuse() -> None:
    """The cached datasets are deliberately reused only across non-overlapping calls."""

    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, _AclModel

    bindings, fake_acl = _python_acl_bindings_with_fake_acl()
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)

    bindings.execute(model, np.zeros((1, 2), dtype=np.float32))
    input_dataset = model.input_dataset
    output_dataset = model.output_dataset
    bindings.execute(model, np.ones((1, 2), dtype=np.float32))

    assert model.input_dataset is input_dataset
    assert model.output_dataset is output_dataset
    assert fake_acl.calls.count("create_dataset:input") == 1
    assert fake_acl.calls.count("create_dataset:output") == 1
    bindings.unload_model(model)


def test_python_acl_binding_unload_model_is_idempotent() -> None:
    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, _AclModel

    bindings, fake_acl = _python_acl_bindings_with_fake_acl()
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)
    bindings.execute(model, np.zeros((1, 2), dtype=np.float32))

    bindings.unload_model(model)
    bindings.unload_model(model)

    assert fake_acl.calls.count("unload") == 1
    assert fake_acl.calls.count("destroy_desc") == 1
    assert fake_acl.memory == {}


def test_python_acl_binding_retries_unload_after_dataset_cleanup_failure() -> None:
    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, BackendUnavailable, _AclModel

    bindings, fake_acl = _python_acl_bindings_with_fake_acl(fail_dataset_count_once=True)
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)
    bindings.execute(model, np.zeros((1, 2), dtype=np.float32))

    with pytest.raises(BackendUnavailable, match="dataset_count"):
        bindings.unload_model(model)
    bindings.unload_model(model)

    assert fake_acl.calls.count("unload") == 1
    assert fake_acl.calls.count("destroy_desc") == 1
    assert fake_acl.memory == {}


def test_python_acl_binding_rejects_execute_after_unload() -> None:
    from deployment.ascend.acl_bindings import ACL_MEMCPY_HOST_TO_DEVICE, BackendUnavailable, _AclModel

    bindings, _fake_acl = _python_acl_bindings_with_fake_acl()
    model = _AclModel(model_id="model", desc="desc", copy_policy=ACL_MEMCPY_HOST_TO_DEVICE)
    bindings.execute(model, np.zeros((1, 2), dtype=np.float32))
    bindings.unload_model(model)

    with pytest.raises(BackendUnavailable, match="unloaded"):
        bindings.execute(model, np.zeros((1, 2), dtype=np.float32))


class FakeAclBindings:
    def __init__(self, *, fail_at: str | None = None, output: np.ndarray | None = None) -> None:
        from deployment.ascend.runtime import AscendRunTiming, TensorSpec

        self.fail_at = fail_at
        self.output = (
            np.asarray([[0.1, 0.9]], dtype=np.float32)
            if output is None
            else np.asarray(output)
        )
        self.inputs = (TensorSpec("features", (1, 11), np.dtype(np.float32)),)
        self.outputs = (TensorSpec("logits", (1, 2), np.dtype(np.float32)),)
        self.timing = AscendRunTiming(0.1, 0.2, 0.1, 0.4)
        self.calls: list[str] = []
        self.live_resources: set[str] = set()

    def initialize(self, device_id: int) -> object:
        self.calls.append("initialize")
        if self.fail_at == "initialize":
            raise RuntimeError("initialize failed")
        self.live_resources.add("runtime")
        return "runtime"

    def finalize(self, runtime: object) -> None:
        self.calls.append("finalize")
        self.live_resources.discard("runtime")

    def load_model(self, runtime: object, path: Path) -> object:
        self.calls.append("load_model")
        if self.fail_at == "load":
            raise RuntimeError("load failed")
        self.live_resources.add("model")
        return "model"

    def unload_model(self, model: object) -> None:
        self.calls.append("unload_model")
        self.live_resources.discard("model")

    def input_specs(self, model: object):
        self.calls.append("input_specs")
        return self.inputs

    def output_specs(self, model: object):
        self.calls.append("output_specs")
        return self.outputs

    def execute(self, model: object, value: np.ndarray):
        self.calls.append("execute")
        if self.fail_at in {"allocate", "copy_h2d", "execute", "copy_d2h"}:
            raise RuntimeError(f"{self.fail_at} failed")
        return (self.output,), self.timing


def _model_file(tmp_path: Path) -> Path:
    path = tmp_path / "model.om"
    path.write_bytes(b"om")
    return path


def test_session_runs_one_finite_tensor_and_releases_resources(tmp_path: Path) -> None:
    from deployment.ascend.runtime import AscendModelSession

    bindings = FakeAclBindings()
    with AscendModelSession(_model_file(tmp_path), bindings=bindings) as session:
        outputs = session.run(np.zeros((1, 11), dtype=np.float32))
        assert session.last_timing == bindings.timing

    assert outputs[0].shape == (1, 2)
    assert bindings.calls == [
        "initialize",
        "load_model",
        "input_specs",
        "output_specs",
        "execute",
        "unload_model",
        "finalize",
    ]
    assert bindings.live_resources == set()


@pytest.mark.parametrize("failure", ("load", "allocate", "copy_h2d", "execute", "copy_d2h"))
def test_session_releases_every_acquired_resource_after_failure(tmp_path: Path, failure: str) -> None:
    from deployment.ascend.runtime import AscendModelSession

    bindings = FakeAclBindings(fail_at=failure)
    if failure == "load":
        with pytest.raises(BackendUnavailable):
            AscendModelSession(_model_file(tmp_path), bindings=bindings)
    else:
        with AscendModelSession(_model_file(tmp_path), bindings=bindings) as session:
            with pytest.raises(RecoverableModelError, match=failure):
                session.run(np.zeros((1, 11), dtype=np.float32))

    assert bindings.live_resources == set()


@pytest.mark.parametrize(
    ("value", "message"),
    (
        (np.zeros((1, 11), dtype=np.float64), "dtype"),
        (np.zeros((11,), dtype=np.float32), "rank"),
        (np.zeros((1, 10), dtype=np.float32), "shape"),
        (np.full((1, 11), np.nan, dtype=np.float32), "NaN or Inf"),
    ),
)
def test_session_rejects_invalid_inputs_before_acl_execution(
    tmp_path: Path, value: np.ndarray, message: str
) -> None:
    from deployment.ascend.runtime import AscendModelSession

    bindings = FakeAclBindings()
    with AscendModelSession(_model_file(tmp_path), bindings=bindings) as session:
        with pytest.raises(ValueError, match=message):
            session.run(value)

    assert bindings.calls.count("execute") == 0


def test_session_rejects_nonfinite_or_wrong_schema_outputs(tmp_path: Path) -> None:
    from deployment.ascend.runtime import AscendModelSession

    for output, message in (
        (np.full((1, 2), np.nan, dtype=np.float32), "NaN or Inf"),
        (np.zeros((1, 3), dtype=np.float32), "shape"),
    ):
        with AscendModelSession(_model_file(tmp_path), bindings=FakeAclBindings(output=output)) as session:
            with pytest.raises(RecoverableModelError, match=message):
                session.run(np.zeros((1, 11), dtype=np.float32))


def test_session_rejects_missing_model_and_is_idempotently_closable(tmp_path: Path) -> None:
    from deployment.ascend.runtime import AscendModelSession

    with pytest.raises(BackendUnavailable, match="does not exist"):
        AscendModelSession(tmp_path / "missing.om", bindings=FakeAclBindings())

    bindings = FakeAclBindings()
    session = AscendModelSession(_model_file(tmp_path), bindings=bindings)
    session.close()
    session.close()
    with pytest.raises(BackendUnavailable, match="closed"):
        session.run(np.zeros((1, 11), dtype=np.float32))
    assert bindings.calls.count("unload_model") == 1
    assert bindings.calls.count("finalize") == 1


def test_multiple_om_sessions_share_one_acl_runtime_and_finalize_after_models_close(tmp_path: Path) -> None:
    from deployment.ascend.runtime import AscendModelSession, AscendRuntime

    bindings = FakeAclBindings()
    first_model = _model_file(tmp_path)
    second_model = tmp_path / "second.om"
    second_model.write_bytes(b"om-two")
    runtime = AscendRuntime(bindings=bindings)
    first = AscendModelSession(first_model, runtime=runtime)
    second = AscendModelSession(second_model, runtime=runtime)

    first.close()
    second.close()
    assert bindings.calls.count("initialize") == 1
    assert bindings.calls.count("finalize") == 0

    runtime.close()
    assert bindings.calls.count("finalize") == 1
