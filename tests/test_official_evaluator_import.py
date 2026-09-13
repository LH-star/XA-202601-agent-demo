import sys

import pytest

from deployment.official_evaluation import _load_evaluator


def test_official_script_supports_postponed_dataclass_annotations(tmp_path):
    script = tmp_path / "evaluate.py"
    script.write_text('from __future__ import annotations\nfrom dataclasses import dataclass\n'
                      '@dataclass\nclass Metrics:\n    score: float\n'
                      'def evaluate_all(): return Metrics(0.5)\n')
    assert _load_evaluator(script).evaluate_all().score == .5


def test_failed_import_restores_previous_module(tmp_path):
    previous = sys.modules.get("xa_official_evaluator")
    script = tmp_path / "broken.py"
    script.write_text('raise RuntimeError("broken evaluator")\n')
    with pytest.raises(RuntimeError, match="broken evaluator"):
        _load_evaluator(script)
    assert sys.modules.get("xa_official_evaluator") is previous
