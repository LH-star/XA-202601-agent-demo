from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import zipfile

import pytest

from tools import package_fallback_deployment as subject


def setup_package(tmp_path, monkeypatch):
    source = tmp_path / "source"
    models = tmp_path / "models"
    models.mkdir()
    identities = {}
    for name in ("sensor", "scene", "decision", "ir_base", "sar_base", "ir_inc", "sar_inc"):
        data = name.encode()
        (models / f"{name}.om").write_bytes(data)
        identities[name] = {"version": f"{name}@1", "sha256": hashlib.sha256(data).hexdigest()}
    profile = SimpleNamespace(models={k: identities[k] for k in ("sensor", "scene", "decision")},
                              states={"base": {"detectors": {"IR": identities["ir_base"], "SAR": identities["sar_base"]}},
                                      "incremental_candidate": {"detectors": {"IR": identities["ir_inc"], "SAR": identities["sar_inc"]}}},
                              sha256="profile")
    monkeypatch.setattr(subject, "load_acceptance_profile", lambda path: profile)
    for name in ("deployment/README.md", "docs/metrics/base_batch_closeout_v1.json"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("evidence")
    bootstrap = tmp_path / "bootstrap.zip"
    bootstrap.write_bytes(b"bootstrap")
    bootstrap.with_suffix(".zip.sha256.txt").write_text(hashlib.sha256(b"bootstrap").hexdigest() + "  bootstrap.zip\n")
    monkeypatch.setattr(subject.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(subject.subprocess, "check_output", lambda args, **k: "commit\n" if "rev-parse" in args else b"source")

    def runtime(*, source_root, output_dir):
        archive = output_dir / "runtime.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("runtime_code/deployment/run_fallback.sh", "script")
        return SimpleNamespace(archive_path=archive)

    monkeypatch.setattr(subject, "build_ascend_deployment_package", runtime)
    return source, models, bootstrap, tmp_path / "delivery.zip"


def test_seven_models_and_every_member_are_sealed(tmp_path, monkeypatch):
    args = setup_package(tmp_path, monkeypatch)
    result = subject.package(*args)
    with zipfile.ZipFile(result) as archive:
        assert len([n for n in archive.namelist() if n.startswith("om/")]) == 7
        manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
        assert manifest["official_submission"] is False
        assert manifest["source_commit"] == "commit"
        sums = archive.read("SHA256SUMS").decode().splitlines()
        assert len(sums) == len(archive.namelist()) - 1
        for line in sums:
            expected, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
    assert b"\r" not in result.with_suffix(".zip.sha256.txt").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        subject.package(*args)


@pytest.mark.parametrize("which", ["model", "bootstrap"])
def test_corrupt_dependency_never_produces_package(tmp_path, monkeypatch, which):
    args = setup_package(tmp_path, monkeypatch)
    path = args[1] / "ir_base.om" if which == "model" else args[2]
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        subject.package(*args)
    assert not args[3].exists()
