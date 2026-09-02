"""Decision package public exports without importing offline-only modules eagerly."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "DecisionPromotionReport": ("decision.reward_evidence", "DecisionPromotionReport"),
    "DecisionRewardError": ("decision.reward_evidence", "DecisionRewardError"),
    "DecisionRewardEvidence": ("decision.reward_evidence", "DecisionRewardEvidence"),
    "EvidenceSource": ("decision.reward_evidence", "EvidenceSource"),
    "RuleBasedPlanner": ("decision.rule_based", "RuleBasedPlanner"),
    "evaluate_decision_promotion": ("decision.reward_evidence", "evaluate_decision_promotion"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load a public offline helper only when its caller explicitly requests it."""

    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
