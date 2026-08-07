"""Offline incremental model evaluator implementing ``IncrementalEvaluator``.

Imports ``ultralytics`` (or heavy inference dependencies) are **deferred**
so that the module can be imported in CI environments without GPU / model
weights.  The ``evaluate`` method and ``build_evaluation_result`` factory
handle all error paths required by the competition contract.
"""

from __future__ import annotations

from common.contracts import IncrementalEvaluationResult, calculate_krr
from common.errors import ContractError
from common.interfaces import IncrementalEvaluator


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

    In the proxy phase (before official incremental data arrives) the
    ``evaluate`` method can be called with pre‑computed mAP50 values
    obtained from an external validation script.  The official
    implementation will integrate with the competition evaluation pipeline.

    Parameters
    ----------
    method:
        Training method identifier (e.g. ``"kd_lwf"``).
    """

    def __init__(self, method: str = "kd_lwf") -> None:
        self.method = method

    def evaluate(
        self,
        base_model_version: str,
        candidate_model_version: str,
        stage: str,
        *,
        old_map_before: float,
        old_map_after: float,
        new_map: float,
        update_time_ms: float,
        promoted: bool = False,
        rejection_reason: str | None = None,
        evaluation_id: str | None = None,
    ) -> IncrementalEvaluationResult:
        """Evaluate a candidate incremental model.

        In the proxy phase, mAP50 values are supplied directly.
        The official implementation will compute them from the competition
        test set.

        Parameters
        ----------
        base_model_version:
            Version of the base model used as the starting point.
        candidate_model_version:
            Version of the incrementally trained candidate.
        stage:
            Incremental stage label.
        old_map_before:
            Pre‑computed old‑class mAP50 of the base model.
        old_map_after:
            Pre‑computed old‑class mAP50 of the candidate.
        new_map:
            Pre‑computed new‑class mAP50 of the candidate.
        update_time_ms:
            Total training time in milliseconds.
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
        eid = evaluation_id or f"eval_{stage}_{candidate_model_version}"
        return build_evaluation_result(
            evaluation_id=eid,
            stage=stage,
            base_model_version=base_model_version,
            candidate_model_version=candidate_model_version,
            method=self.method,
            old_map_before=old_map_before,
            old_map_after=old_map_after,
            new_map=new_map,
            update_time_ms=update_time_ms,
            promoted=promoted,
            rejection_reason=rejection_reason,
        )
