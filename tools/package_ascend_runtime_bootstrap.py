"""Build a minimal offline Python 3.10 AArch64 runtime bootstrap archive."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zipfile


class BootstrapPackageError(ValueError):
    """Raised when a wheelhouse cannot produce a reproducible board bootstrap."""


@dataclass(frozen=True, slots=True)
class BootstrapPackageResult:
    archive_path: Path
    sha256_path: Path
    sha256: str


_REQUIRED_WHEEL_PREFIXES = (
    "pip_",
    "setuptools_",
    "wheel_",
    "numpy_",
    "pillow_",
    "pyyaml_",
    "opencv_python_headless_",
)

_REQUIREMENTS = """numpy==1.26.4
Pillow==10.4.0
PyYAML==6.0.2
opencv-python-headless==4.10.0.84
"""

_INSTALLER = r'''#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON_EXECUTABLE:-python3.10}"
VENV="${1:-/root/xa-202601/venv}"

if ! "$PYTHON" -c "import acl"; then
  echo "error: source the CANN set_env.sh before running this installer" >&2
  exit 2
fi

"$PYTHON" -m venv --without-pip "$VENV"
SITE_PACKAGES="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
PIP_WHEEL="$(find "$ROOT/wheelhouse" -maxdepth 1 -type f -name 'pip-*.whl' -print -quit)"

if [[ -z "$PIP_WHEEL" ]]; then
  echo "error: packaged pip wheel is missing" >&2
  exit 2
fi

"$VENV/bin/python" - "$PIP_WHEEL" "$SITE_PACKAGES" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

wheel_path, site_packages = map(Path, sys.argv[1:])
site_packages.mkdir(parents=True, exist_ok=True)
with ZipFile(wheel_path) as archive:
    archive.extractall(site_packages)
PY

"$VENV/bin/python" -m pip install --no-index --find-links "$ROOT/wheelhouse" \
  --upgrade pip setuptools wheel
"$VENV/bin/python" -m pip install --no-index --find-links "$ROOT/wheelhouse" \
  --requirement "$ROOT/bootstrap/requirements-python310-aarch64.txt"
"$VENV/bin/python" - <<'PY'
import acl
import cv2
import numpy
import PIL
import yaml

print("ACL:", acl.__file__)
print("NumPy:", numpy.__version__)
print("Pillow:", PIL.__version__)
print("OpenCV:", cv2.__version__)
print("PyYAML:", yaml.__version__)
PY
'''


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _wheel_key(path: Path) -> str:
    return path.name.lower().replace("-", "_")


def _load_wheels(wheelhouse: Path) -> tuple[Path, ...]:
    if not wheelhouse.is_dir():
        raise BootstrapPackageError(f"wheelhouse does not exist: {wheelhouse}")

    wheels = tuple(sorted(wheelhouse.glob("*.whl"), key=lambda item: item.name.lower()))
    for prefix in _REQUIRED_WHEEL_PREFIXES:
        if not any(_wheel_key(wheel).startswith(prefix) for wheel in wheels):
            raise BootstrapPackageError(f"wheelhouse is missing required {prefix.rstrip('_')} wheel")

    for name in ("numpy", "pillow", "pyyaml", "opencv_python_headless"):
        matching = [wheel.name.lower() for wheel in wheels if _wheel_key(wheel).startswith(f"{name}_")]
        if not any("aarch64" in item and ("cp310" in item or "abi3" in item) for item in matching):
            raise BootstrapPackageError(f"wheelhouse lacks a Python 3.10 AArch64 {name} wheel")
    return wheels


def _archive_entries(wheels: tuple[Path, ...]) -> dict[str, bytes]:
    entries = {
        "bootstrap/install_runtime.sh": _INSTALLER.encode("utf-8"),
        "bootstrap/requirements-python310-aarch64.txt": _REQUIREMENTS.encode("utf-8"),
    }
    entries.update({f"wheelhouse/{wheel.name}": wheel.read_bytes() for wheel in wheels})
    return entries


def build_bootstrap_package(*, wheelhouse: Path, output_dir: Path) -> BootstrapPackageResult:
    """Create a deterministic archive from a pre-downloaded compatible wheelhouse."""

    wheels = _load_wheels(wheelhouse)
    entries = _archive_entries(wheels)
    file_manifest = {
        name: {"size": len(content), "sha256": _sha256_bytes(content)}
        for name, content in sorted(entries.items())
    }
    manifest = {
        "format_version": 1,
        "target": {"architecture": "aarch64", "python": "3.10"},
        "files": file_manifest,
    }
    entries["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "ascend310b4-runtime-bootstrap.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o755 << 16 if name.endswith(".sh") else 0o644 << 16
            archive.writestr(info, entries[name])

    archive_sha256 = _sha256_file(archive_path)
    sha256_path = output_dir / f"{archive_path.name}.sha256.txt"
    sha256_path.write_text(f"{archive_sha256}  {archive_path.name}\n", encoding="utf-8")
    return BootstrapPackageResult(archive_path, sha256_path, archive_sha256)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package an offline Ascend 310B4 Python runtime bootstrap.")
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_bootstrap_package(wheelhouse=args.wheelhouse, output_dir=args.output)
    print(
        json.dumps(
            {
                "ok": True,
                "archive": str(result.archive_path),
                "sha256_path": str(result.sha256_path),
                "sha256": result.sha256,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
