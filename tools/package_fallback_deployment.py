"""Seal a runnable seven-OM engineering package with explicit pending-score status."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from deployment.acceptance import load_acceptance_profile
from tools.check_base_batch import digest
from tools.package_ascend_deployment import build_ascend_deployment_package


def package(source: Path, models: Path, bootstrap: Path, output: Path) -> Path:
    profile = load_acceptance_profile(source / "configs/competition_acceptance_v3.yaml")
    identities = list(profile.models.values())
    identities.extend(profile.states[state]["detectors"][sensor]
                      for state in ("base", "incremental_candidate") for sensor in ("IR", "SAR"))
    model_files = []
    for item in identities:
        path = models / (item["version"].split("@", 1)[0] + ".om")
        if digest(path) != item["sha256"]:
            raise ValueError(f"model hash mismatch: {path.name}")
        model_files.append(path)
    checksum = bootstrap.with_suffix(".zip.sha256.txt").read_text(encoding="utf-8").split()[0]
    if digest(bootstrap) != checksum:
        raise ValueError("bootstrap hash mismatch")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=source, check=True, capture_output=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    source_zip = subprocess.check_output(["git", "archive", "--format=zip", "HEAD"], cwd=source)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("package output already exists")
    with tempfile.TemporaryDirectory() as temporary:
        runtime = build_ascend_deployment_package(source_root=source, output_dir=Path(temporary))
        with zipfile.ZipFile(runtime.archive_path) as archive:
            entries = {name: archive.read(name) for name in archive.namelist() if name.startswith("runtime_code/")}
        entries["source.zip"] = source_zip
        entries["DEPLOYMENT.md"] = (source / "deployment/README.md").read_bytes()
        entries["batch_evidence.json"] = (source / "docs/metrics/base_batch_closeout_v1.json").read_bytes()
        manifest = {"status": "engineering_fallback_with_known_precision_risk", "official_submission": False,
                    "source_commit": commit, "profile_sha256": profile.sha256,
                    "models": identities, "bootstrap_sha256": checksum,
                    "pending": ["official hidden-test scores", "final competition materials"],
                    "risk": "SAR conversion audit mAP50 0.510011 -> 0.494426 on 23 local test images"}
        entries["PACKAGE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(entries.items()):
                archive.writestr(name, data)
            for path in model_files:
                archive.write(path, "om/" + path.name)
            archive.write(bootstrap, bootstrap.name)
        # Verify every stored byte before sealing the inventory.
        with zipfile.ZipFile(output) as archive:
            if archive.testzip() is not None:
                raise ValueError("package CRC verification failed")
            sums = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
        with zipfile.ZipFile(output, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("SHA256SUMS", "".join(f"{value}  {name}\n" for name, value in sorted(sums.items())))
    output.with_suffix(".zip.sha256.txt").write_bytes(f"{digest(output)}  {output.name}\n".encode("utf-8"))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = package(args.source_root, args.models, args.bootstrap, args.output)
    print(json.dumps({"archive": str(path), "sha256": digest(path), "bytes": path.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
