"""Portable path helpers for CSV and JSON manifests."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_manifest_path(value: str, manifest_path: str | Path) -> Path:
    """Resolve a manifest value while preserving legacy absolute paths."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(manifest_path).resolve().parent / path).resolve()


def path_relative_to_manifest(target: str | Path, manifest_path: str | Path) -> str:
    """Return a cross-platform relative path anchored at a manifest file."""
    relative = os.path.relpath(Path(target).resolve(), Path(manifest_path).resolve().parent)
    return Path(relative).as_posix()
