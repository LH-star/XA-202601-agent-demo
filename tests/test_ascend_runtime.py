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
