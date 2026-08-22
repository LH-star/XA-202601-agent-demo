from __future__ import annotations

from pathlib import Path

import tests


ROOT = Path(__file__).resolve().parents[1]


def test_local_tests_package_wins_over_third_party_tests_package() -> None:
    assert Path(tests.__file__).resolve() == ROOT / "tests" / "__init__.py"
