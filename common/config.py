"""YAML configuration loader."""

from pathlib import Path
from typing import Any

import yaml

from common.errors import ConfigError


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise ConfigError(f"config file does not exist: {config_path}")
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"unable to read config: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("seed"), int):
        raise ConfigError("seed must be an integer")
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("classes_file"):
        raise ConfigError("dataset.classes_file is required")
    classes_file = Path(dataset["classes_file"])
    if not classes_file.is_absolute():
        classes_file = (config_path.parent / classes_file).resolve()
    if not classes_file.is_file():
        raise ConfigError(f"classes_file does not exist: {classes_file}")
    dataset["classes_file"] = classes_file
    return config

