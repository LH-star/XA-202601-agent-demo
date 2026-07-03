from pathlib import Path

import pytest

from common.config import load_config
from common.errors import ConfigError


def test_load_config_requires_existing_classes_file(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "seed: 42\ndataset:\n  classes_file: missing.txt\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="classes_file"):
        load_config(path)

