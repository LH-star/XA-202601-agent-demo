from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from tools.package_ascend_runtime_bootstrap import BootstrapPackageError, build_bootstrap_package


def _write_wheelhouse(root: Path) -> Path:
    wheelhouse = root / "wheelhouse"
    wheelhouse.mkdir()
    for name in (
        "pip-24.2-py3-none-any.whl",
        "setuptools-75.1.0-py3-none-any.whl",
        "wheel-0.44.0-py3-none-any.whl",
        "numpy-1.26.4-cp310-cp310-manylinux_2_17_aarch64.whl",
        "Pillow-10.4.0-cp310-cp310-manylinux_2_17_aarch64.whl",
        "PyYAML-6.0.2-cp310-cp310-manylinux_2_17_aarch64.whl",
        "opencv_python_headless-4.10.0.84-cp37-abi3-manylinux_2_17_aarch64.whl",
    ):
        (wheelhouse / name).write_bytes(name.encode("ascii"))
    return wheelhouse


def test_build_bootstrap_package_contains_only_verified_runtime_files(tmp_path: Path) -> None:
    result = build_bootstrap_package(
        wheelhouse=_write_wheelhouse(tmp_path),
        output_dir=tmp_path / "output",
    )

    with zipfile.ZipFile(result.archive_path) as archive:
        names = archive.namelist()
        assert names == sorted(names)
        assert "bootstrap/install_runtime.sh" in names
        assert "bootstrap/requirements-python310-aarch64.txt" in names
        assert "wheelhouse/numpy-1.26.4-cp310-cp310-manylinux_2_17_aarch64.whl" in names
        assert not any(name.endswith((".pt", ".onnx", ".om")) for name in names)

        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["target"] == {"architecture": "aarch64", "python": "3.10"}
        assert manifest["files"]["bootstrap/install_runtime.sh"]["sha256"]

    assert result.sha256_path.read_text(encoding="utf-8").startswith(result.sha256)


def test_build_bootstrap_package_rejects_wheelhouse_without_pip(tmp_path: Path) -> None:
    wheelhouse = _write_wheelhouse(tmp_path)
    next(wheelhouse.glob("pip-*.whl")).unlink()

    with pytest.raises(BootstrapPackageError, match="pip wheel"):
        build_bootstrap_package(wheelhouse=wheelhouse, output_dir=tmp_path / "output")
