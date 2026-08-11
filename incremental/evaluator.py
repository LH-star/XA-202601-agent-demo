"""Offline incremental model evaluator implementing ``IncrementalEvaluator``.

Imports ``ultralytics`` (or heavy inference dependencies) are **deferred**
so that the module can be imported in CI environments without GPU / model
weights.  The ``evaluate`` method and ``build_evaluation_result`` factory
handle all error paths required by the competition contract.
"""

from __future__ import annotations

from dataclasses import dataclass

from common.contracts import IncrementalEvaluationResult, calculate_krr
from common.errors import ContractError
from common.interfaces import IncrementalEvaluator


# ---------------------------------------------------------------------------
# Metrics input object — decouples pre-computed mAP values from the
# Protocol-mandated ``evaluate(base_model_version, candidate_model_version, stage)``.
# ---------------------------------------------------------------------------


@dataclass
class IncrementalMetrics:
    """Pre-computed metrics for an incremental evaluation.

    Used in the proxy phase when mAP50 values are obtained externally.
    The official implementation will compute these from the competition
    test set internally and will not require this object to be populated
    by the caller.

    Parameters
    ----------
    old_map_before:
        Old‑class mAP50 of the **base** model (before incremental training).
    old_map_after:
        Old‑class mAP50 of the **candidate** model (after training).
    new_map:
        New‑class mAP50 of the candidate model.
    update_time_ms:
        Wall‑clock training time in milliseconds.
    """

    old_map_before: float
    old_map_after: float
    new_map: float
    update_time_ms: float


# ---------------------------------------------------------------------------
# build_evaluation_result — single entry point for validated results
# ---------------------------------------------------------------------------


def build_evaluation_result(
    evaluation_id: str,
    stage: str,
    base_model_version: str,
    candidate_model_version: str,
    method: str,
    old_map_before: float,
    old_map_after: float,
    new_map: float,
    update_time_ms: float,
    promoted: bool,
    rejection_reason: str | None = None,
) -> IncrementalEvaluationResult:
    """Construct an ``IncrementalEvaluationResult`` with full validation.

    This is the single entry point for creating evaluation results —
    it computes KRR via :func:`common.contracts.calculate_krr` and
    enforces every edge case required by the competition contract.

    Parameters
    ----------
    evaluation_id:
        Unique identifier for this evaluation run.
    stage:
        Incremental stage label (e.g. ``"incremental_round_1"``).
    base_model_version:
        Version string of the base model.
    candidate_model_version:
        Version string of the candidate (incrementally trained) model.
    method:
        Training method identifier in snake_case (e.g. ``"kd_lwf"``).
    old_map_before:
        Old‑class mAP50 of the **base** model (before incremental training).
    old_map_after:
        Old‑class mAP50 of the **candidate** model (after training).
    new_map:
        New‑class mAP50 of the candidate model.
    update_time_ms:
        Wall‑clock training time in milliseconds.
    promoted:
        Whether the candidate should replace the stable model.
    rejection_reason:
        Required when *promoted* is ``False``; must be ``None`` when
        *promoted* is ``True``.

    Returns
    -------
    IncrementalEvaluationResult
        A frozen, validated result.

    Raises
    ------
    ContractError
        If any validation rule is violated (zero old_map_before,
        non‑finite values, promoted / rejection_reason mismatch, etc.).
    """
    # --- promoted / rejection_reason consistency ---------------------------
    if not isinstance(promoted, bool):
        raise ContractError("promoted must be a boolean")
    if promoted and rejection_reason is not None:
        raise ContractError(
            "rejection_reason must be None when promoted is True"
        )
    if not promoted and rejection_reason is None:
        raise ContractError(
            "rejection_reason is required when promoted is False"
        )
    if rejection_reason is not None and (
        not isinstance(rejection_reason, str) or not rejection_reason.strip()
    ):
        raise ContractError("rejection_reason must be a non-empty string")

    # --- KRR computation (raises ContractError on invalid inputs) -----------
    krr = calculate_krr(old_map_before, old_map_after)

    return IncrementalEvaluationResult(
        evaluation_id=evaluation_id,
        stage=stage,
        base_model_version=base_model_version,
        candidate_model_version=candidate_model_version,
        method=method,
        old_map_before=old_map_before,
        old_map_after=old_map_after,
        krr=krr,
        new_map=new_map,
        update_time_ms=update_time_ms,
        promoted=promoted,
        rejection_reason=rejection_reason,
    )


# ---------------------------------------------------------------------------
# IncrementalEvaluator — Protocol implementation
# ---------------------------------------------------------------------------


class IncrementalEvaluatorImpl:
    """Offline incremental model evaluator.

    Implements :class:`common.interfaces.IncrementalEvaluator`.

    The evaluator is responsible for computing old‑class mAP50 before/after
    incremental training, new‑class mAP50, KRR, and producing a promotion
    decision.  It does **not** train or update model weights.

    **Protocol-compatible signature** (Contracts v1)::

        evaluate(base_model_version, candidate_model_version, stage)
        → IncrementalEvaluationResult

    In the proxy phase (before official incremental data arrives) the
    mAP50 values are provided via :meth:`set_metrics` (or passed through
    ``__init__``) and consumed by ``evaluate()``.  The official
    implementation will compute mAP50 internally from the competition
    test set.

    Parameters
    ----------
    method:
        Training method identifier (e.g. ``"kd_lwf"``).
    metrics:
        Optional pre‑computed :class:`IncrementalMetrics` for the proxy phase.
    """

    def __init__(
        self,
        method: str = "kd_lwf",
        metrics: IncrementalMetrics | None = None,
    ) -> None:
        self.method = method
        self._metrics = metrics

    # ------------------------------------------------------------------
    # Protocol-compatible entry point
    # ------------------------------------------------------------------

    def evaluate(
        self,
        base_model_version: str,
        candidate_model_version: str,
        stage: str,
    ) -> IncrementalEvaluationResult:
        """Evaluate a candidate incremental model.

        Implements
        :meth:`common.interfaces.IncrementalEvaluator.evaluate`.

        When *metrics* have been set (via ``__init__`` or
        :meth:`set_metrics`), they are consumed to produce the result.
        Otherwise this is a placeholder that raises ``NotImplementedError``
        — the official implementation will compute mAP50 internally.

        Parameters
        ----------
        base_model_version:
            Version of the base model used as the starting point.
        candidate_model_version:
            Version of the incrementally trained candidate.
        stage:
            Incremental stage label.

        Returns
        -------
        IncrementalEvaluationResult

        Raises
        ------
        NotImplementedError
            If no metrics have been set and the evaluator cannot compute
            mAP50 internally (proxy phase without pre‑computed values).
        """
        if self._metrics is None:
            raise NotImplementedError(
                "IncrementalEvaluatorImpl.evaluate() requires metrics to be "
                "set via __init__(metrics=...) or set_metrics().  "
                "In the proxy phase, pass pre-computed mAP50 values via "
                "IncrementalMetrics.  The official implementation will "
                "compute these internally."
            )

        evaluation_id = f"eval_{stage}_{candidate_model_version}"
        return build_evaluation_result(
            evaluation_id=evaluation_id,
            stage=stage,
            base_model_version=base_model_version,
            candidate_model_version=candidate_model_version,
            method=self.method,
            old_map_before=self._metrics.old_map_before,
            old_map_after=self._metrics.old_map_after,
            new_map=self._metrics.new_map,
            update_time_ms=self._metrics.update_time_ms,
            promoted=False,  # caller should use evaluate_with_decision for promote/reject
            rejection_reason="pending_decision",
        )

    # ------------------------------------------------------------------
    # Extended API (proxy phase)
    # ------------------------------------------------------------------

    def set_metrics(self, metrics: IncrementalMetrics) -> None:
        """Provide pre‑computed mAP50 values for the proxy phase.

        Must be called before :meth:`evaluate`.
        """
        self._metrics = metrics

    def evaluate_with_decision(
        self,
        base_model_version: str,
        candidate_model_version: str,
        stage: str,
        *,
        promoted: bool,
        rejection_reason: str | None = None,
        evaluation_id: str | None = None,
    ) -> IncrementalEvaluationResult:
        """Evaluate and explicitly set the promote/reject decision.

        This is the full proxy‑phase entry point used by the CLI.
        It requires metrics to have been set via ``__init__`` or
        :meth:`set_metrics`.

        Parameters
        ----------
        base_model_version:
            Version of the base model.
        candidate_model_version:
            Version of the candidate model.
        stage:
            Incremental stage label.
        promoted:
            Whether to promote the candidate.
        rejection_reason:
            Required when *promoted* is ``False``.
        evaluation_id:
            Auto‑generated if not provided.

        Returns
        -------
        IncrementalEvaluationResult
        """
        if self._metrics is None:
            raise ContractError(
                "Metrics must be set before calling evaluate_with_decision(). "
                "Use set_metrics() or pass metrics to __init__."
            )
        eid = evaluation_id or f"eval_{stage}_{candidate_model_version}"
        return build_evaluation_result(
            evaluation_id=eid,
            stage=stage,
            base_model_version=base_model_version,
            candidate_model_version=candidate_model_version,
            method=self.method,
            old_map_before=self._metrics.old_map_before,
            old_map_after=self._metrics.old_map_after,
            new_map=self._metrics.new_map,
            update_time_ms=self._metrics.update_time_ms,
            promoted=promoted,
            rejection_reason=rejection_reason,
        )
