from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import yaml

from deployment.ascend.convert_atc import execute_conversion, load_deployment_spec


def _write_spec(tmp_path: Path, sha256: str) -> Path:
    path = tmp_path / "spec.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "spec_version": "1.0",
                "model_id": "decision_v1",
                "registry_model_id": "decision_v1_onnx",
                "model_version": "1.0.0",
                "artifact_path": "artifacts/models/decision/decision_v1/model.onnx",
                "sha256": sha256,
                "opset_version": 17,
                "inputs": [{"name": "features", "shape": [1, 11], "dtype": "float32"}],
                "outputs": [{"name": "logits", "shape": [1, 2], "dtype": "float32"}],
                "atc": {"input_format": "ND", "framework": 5},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


class FakeAtcRunner:
    def __init__(self, *, om_bytes: bytes | None, returncode: int = 0):
        self.om_bytes = om_bytes
        self.returncode = returncode
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, command: list[str], **kwargs: object) -> SimpleNamespace:
        assert kwargs["shell"] is False
        self.calls.append(tuple(command))
        if command[1:] == ["--help"]:
            return SimpleNamespace(returncode=0, stdout="usage: atc <args>\n", stderr="")
        if self.om_bytes is not None:
            output = next(item.split("=", 1)[1] for item in command if item.startswith("--output="))
            path = Path(kwargs["cwd"]) / f"{output}.om"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.om_bytes)
        return SimpleNamespace(returncode=self.returncode, stdout="converted\n", stderr="")


def test_execute_conversion_requires_om_and_records_hashes(tmp_path: Path) -> None:
    onnx = tmp_path / "artifacts/models/decision/decision_v1/model.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"formal-onnx")
    spec = load_deployment_spec(_write_spec(tmp_path, hashlib.sha256(onnx.read_bytes()).hexdigest()))
    runner = FakeAtcRunner(om_bytes=b"real-om")

    report = execute_conversion(
        spec,
        repository_root=tmp_path,
        output_prefix=Path("artifacts/models/deployment/ascend310b4/decision_v1/model"),
        soc_version="Ascend310B4",
        cann_version="7.0.RC1",
        run=runner,
    )

    assert report["status"] == "pass"
    assert report["atc_verified"] is True
    assert report["source_sha256"] == spec.sha256
    assert report["om_sha256"] == hashlib.sha256(b"real-om").hexdigest()
    assert report["om_path"] == "artifacts/models/deployment/ascend310b4/decision_v1/model.om"
    assert report["atc_help"]["returncode"] == 0


def test_execute_conversion_rejects_zero_exit_without_om(tmp_path: Path) -> None:
    onnx = tmp_path / "artifacts/models/decision/decision_v1/model.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"formal-onnx")
    spec = load_deployment_spec(_write_spec(tmp_path, hashlib.sha256(onnx.read_bytes()).hexdigest()))

    report = execute_conversion(
        spec,
        repository_root=tmp_path,
        output_prefix=Path("artifacts/models/deployment/ascend310b4/decision_v1/model"),
        soc_version="Ascend310B4",
        cann_version="7.0.RC1",
        run=FakeAtcRunner(om_bytes=None),
    )

    assert report["status"] == "fail"
    assert report["error"] == "atc_succeeded_without_om"
    assert report["atc_verified"] is False
