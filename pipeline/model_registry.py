"""Load and validate model artifact metadata without loading model weights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from types import MappingProxyType
from typing import Any, Mapping
import unicodedata

import yaml

from common.errors import ConfigError


_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_MODULES = {"scene", "quality", "decision", "detection", "incremental", "deployment"}
_WINDOWS_INVALID_PATH_CHARACTERS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_PATH_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} must be a non-empty string")
    return value.strip()


def _validate_portable_path_component(component: str, field: str) -> None:
    if component.endswith((".", " ")):
        raise ConfigError(f"{field} contains a path component with a trailing dot or space")
    if any(
        character in _WINDOWS_INVALID_PATH_CHARACTERS
        or unicodedata.category(character) == "Cc"
        for character in component
    ):
        raise ConfigError(f"{field} contains a Windows-invalid path character")
    reserved_base = component.split(".", 1)[0].rstrip(" ").casefold()
    if reserved_base in _WINDOWS_RESERVED_PATH_NAMES:
        raise ConfigError(f"{field} contains a Windows-reserved path component: {component}")


def _relative_path(value: Any, field: str, *, model_artifact: bool = False) -> Path:
    text = _required_text(value, field)
    if "\\" in text:
        raise ConfigError(f"{field} must use POSIX path separators")
    posix_path = PurePosixPath(text)
    windows_path = PureWindowsPath(text)
    if (
        posix_path.is_absolute()
        or posix_path.drive
        or windows_path.is_absolute()
        or windows_path.drive
    ):
        raise ConfigError(f"{field} must be a repository-relative path")
    if ".." in posix_path.parts or ".." in windows_path.parts:
        raise ConfigError(f"{field} must not escape the repository")
    for component in posix_path.parts:
        _validate_portable_path_component(component, field)
    if model_artifact and tuple(posix_path.parts[:2]) != ("artifacts", "models"):
        raise ConfigError(f"{field} must be under artifacts/models")
    return Path(*posix_path.parts)


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    model_id: str
    version: str
    owner: str
    module: str
    backend: str
    artifact_path: Path
    dataset_version: str
    reproduce_command: str
    sha256: str | None = None
    input_size: tuple[int, int] | None = None
    config_path: Path | None = None
    metrics_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ModelRegistry:
    registry_version: str
    models: Mapping[str, ModelArtifact]

    def get(self, model_id: str) -> ModelArtifact:
        try:
            return self.models[model_id]
        except KeyError as exc:
            raise ConfigError(f"unknown model_id: {model_id}") from exc


def _parse_model(raw: Any) -> ModelArtifact:
    if not isinstance(raw, dict):
        raise ConfigError("each models entry must be an object")
    invalid_field_names = sorted(
        f"{field!r} ({type(field).__name__})"
        for field in raw
        if not isinstance(field, str)
    )
    if invalid_field_names:
        raise ConfigError(f"model field names must be strings: {invalid_field_names}")
    allowed_fields = {
        "model_id",
        "version",
        "owner",
        "module",
        "backend",
        "artifact_path",
        "dataset_version",
        "reproduce_command",
        "sha256",
        "input_size",
        "config_path",
        "metrics_path",
    }
    unknown_fields = set(raw) - allowed_fields
    if unknown_fields:
        raise ConfigError(f"unknown model fields: {sorted(unknown_fields)}")
    model_id = _required_text(raw.get("model_id"), "model_id")
    if not _ID_PATTERN.fullmatch(model_id):
        raise ConfigError("model_id must use lower snake_case")
    module = _required_text(raw.get("module"), "module")
    if module not in _MODULES:
        raise ConfigError(f"unsupported module: {module}")

    digest = raw.get("sha256")
    if digest is not None and (not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest)):
        raise ConfigError("sha256 must contain exactly 64 lowercase hexadecimal characters")

    input_size = raw.get("input_size")
    parsed_size = None
    if input_size is not None:
        if (
            not isinstance(input_size, list)
            or len(input_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in input_size)
        ):
            raise ConfigError("input_size must be [width, height] with positive integers")
        parsed_size = (input_size[0], input_size[1])

    def optional_path(field: str) -> Path | None:
        value = raw.get(field)
        return None if value is None else _relative_path(value, field)

    return ModelArtifact(
        model_id=model_id,
        version=_required_text(raw.get("version"), "version"),
        owner=_required_text(raw.get("owner"), "owner"),
        module=module,
        backend=_required_text(raw.get("backend"), "backend"),
        artifact_path=_relative_path(raw.get("artifact_path"), "artifact_path", model_artifact=True),
        dataset_version=_required_text(raw.get("dataset_version"), "dataset_version"),
        reproduce_command=_required_text(raw.get("reproduce_command"), "reproduce_command"),
        sha256=digest,
        input_size=parsed_size,
        config_path=optional_path("config_path"),
        metrics_path=optional_path("metrics_path"),
    )


def load_model_registry(path: str | Path) -> ModelRegistry:
    """Read model metadata; model files may live outside Git and need not exist yet."""

    registry_path = Path(path)
    try:
        raw = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"unable to load model registry: {registry_path}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("model registry must be an object")
    version = _required_text(raw.get("registry_version"), "registry_version")
    entries = raw.get("models")
    if not isinstance(entries, list):
        raise ConfigError("models must be an array")

    models: dict[str, ModelArtifact] = {}
    for entry in entries:
        model = _parse_model(entry)
        if model.model_id in models:
            raise ConfigError(f"duplicate model_id: {model.model_id}")
        models[model.model_id] = model
    return ModelRegistry(version, MappingProxyType(models))
