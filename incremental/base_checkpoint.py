"""Verify formal incremental base weights against the model registry."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import hmac
from pathlib import Path

from common.errors import ConfigError
from pipeline.model_registry import load_model_registry


_DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_registry.yaml"


@dataclass(frozen=True, slots=True)
class VerifiedCheckpoint:
    model_id: str
    path: Path
    sha256: str


def sha256_file(path: str | Path) -> str:
    checkpoint_path = Path(path)
    digest = sha256()
    try:
        with checkpoint_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ConfigError(f"unable to read base checkpoint: {checkpoint_path}") from exc
    return digest.hexdigest()


def verify_registered_checkpoint(
    *,
    model_version: str,
    checkpoint_path: str | Path,
    registry_path: str | Path = _DEFAULT_REGISTRY_PATH,
) -> VerifiedCheckpoint:
    """Return a verified base checkpoint or reject an unregistered artifact."""

    if not isinstance(model_version, str) or not model_version.strip():
        raise ConfigError("base model_version must be a non-empty string")
    path = Path(checkpoint_path).resolve()
    if not path.is_file():
        raise ConfigError(f"base checkpoint not found: {path}")

    resource = load_model_registry(registry_path).get(model_version.strip())
    if resource.module != "detection" or resource.backend != "pytorch":
        raise ConfigError(
            "formal incremental base model must be a PyTorch detection resource"
        )
    if resource.sha256 is None:
        raise ConfigError(
            f"registered base model {resource.model_id} must declare sha256"
        )

    actual = sha256_file(path)
    if not hmac.compare_digest(actual, resource.sha256):
        raise ConfigError(
            f"sha256 mismatch for registered base model {resource.model_id}"
        )
    return VerifiedCheckpoint(resource.model_id, path, actual)
