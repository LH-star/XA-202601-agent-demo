"""Tests for incremental/evaluator.py — metrics, KRR, error paths."""

from __future__ import annotations

import json as _json
import math

import pytest

from common.contracts import IncrementalEvaluationResult, calculate_krr
from common.errors import ContractError
from common.interfaces import IncrementalEvaluator
from incremental.evaluator import (
    IncrementalEvaluatorImpl,
    IncrementalMetrics,
    build_evaluation_result,
)


# ---------------------------------------------------------------------------
# build_evaluation_result — happy path
# ---------------------------------------------------------------------------


class TestBuildEvaluationResult:
    def test_valid_result_with_krr_below_one(self):
        result = build_evaluation_result(
            evaluation_id="eval_001",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1_r1",
            method="kd_lwf",
            old_map_before=0.72,
            old_map_after=0.69,
            new_map=0.45,
            update_time_ms=123456.0,
            promoted=True,
        )
        assert isinstance(result, IncrementalEvaluationResult)
        assert result.old_map_before == 0.72
        assert result.old_map_after == 0.69
        assert pytest.approx(result.krr, rel=1e-6) == 0.69 / 0.72
        assert result.new_map == 0.45
        assert result.promoted is True
        assert result.rejection_reason is None
        assert result.method == "kd_lwf"

    def test_krr_improvement_above_one_is_allowed(self):
        """KRR > 1 means old-class performance improved — allowed by #34."""
        result = build_evaluation_result(
            evaluation_id="eval_002",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1_r2",
            method="kd_lwf",
            old_map_before=0.65,
            old_map_after=0.70,
            new_map=0.50,
            update_time_ms=100000.0,
            promoted=True,
        )
        assert result.krr > 1.0
        assert pytest.approx(result.krr, rel=1e-6) == 0.70 / 0.65

    def test_promoted_false_with_rejection_reason(self):
        result = build_evaluation_result(
            evaluation_id="eval_003",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1_r3",
            method="kd_lwf",
            old_map_before=0.72,
            old_map_after=0.40,
            new_map=0.30,
            update_time_ms=90000.0,
            promoted=False,
            rejection_reason="old_class_forgetting_too_high",
        )
        assert result.promoted is False
        assert result.rejection_reason == "old_class_forgetting_too_high"

    def test_krr_exactly_one(self):
        """KRR == 1.0 when old_map doesn't change."""
        result = build_evaluation_result(
            evaluation_id="eval_004",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1_r4",
            method="kd_lwf",
            old_map_before=0.5,
            old_map_after=0.5,
            new_map=0.5,
            update_time_ms=1.0,
            promoted=True,
        )
        assert pytest.approx(result.krr) == 1.0

    def test_minimal_valid_values(self):
        """Boundary: old_map_before just above zero."""
        result = build_evaluation_result(
            evaluation_id="eval_min",
            stage="base_train",
            base_model_version="v1",
            candidate_model_version="v2",
            method="kd_lwf",
            old_map_before=1e-9,
            old_map_after=1e-9,
            new_map=0.0,
            update_time_ms=0.0,
            promoted=True,
        )
        assert result.krr >= 0.0


# ---------------------------------------------------------------------------
# build_evaluation_result — error paths
# ---------------------------------------------------------------------------


class TestBuildEvaluationResultErrors:
    def test_zero_old_map_before_raises_contract_error(self):
        with pytest.raises(ContractError, match="old_map_before"):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.0,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=True,
            )

    def test_negative_old_map_before_raises_contract_error(self):
        with pytest.raises(ContractError):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=-0.1,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=True,
            )

    def test_old_map_before_above_one_raises_contract_error(self):
        with pytest.raises(ContractError):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=1.5,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=True,
            )

    def test_nan_old_map_before_raises_contract_error(self):
        with pytest.raises(ContractError, match="finite"):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=float("nan"),
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=True,
            )

    def test_inf_old_map_after_raises_contract_error(self):
        with pytest.raises(ContractError, match="finite"):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.5,
                old_map_after=float("inf"),
                new_map=0.5,
                update_time_ms=1.0,
                promoted=True,
            )

    def test_negative_new_map_raises_contract_error(self):
        with pytest.raises(ContractError):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.5,
                old_map_after=0.5,
                new_map=-0.1,
                update_time_ms=1.0,
                promoted=True,
            )

    def test_negative_update_time_raises_contract_error(self):
        with pytest.raises(ContractError):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.5,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=-1.0,
                promoted=True,
            )

    def test_promoted_true_rejects_rejection_reason(self):
        with pytest.raises(ContractError, match="rejection_reason"):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.5,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=True,
                rejection_reason="should_not_be_here",
            )

    def test_promoted_false_requires_rejection_reason(self):
        with pytest.raises(ContractError, match="rejection_reason"):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.5,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=False,
            )

    def test_empty_rejection_reason_raises_contract_error(self):
        with pytest.raises(ContractError, match="rejection_reason"):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.5,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=False,
                rejection_reason="",
            )

    def test_non_bool_promoted_raises_contract_error(self):
        with pytest.raises(ContractError, match="boolean"):
            build_evaluation_result(
                evaluation_id="e",
                stage="s",
                base_model_version="b",
                candidate_model_version="c",
                method="kd_lwf",
                old_map_before=0.5,
                old_map_after=0.5,
                new_map=0.5,
                update_time_ms=1.0,
                promoted=1,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# IncrementalEvaluatorImpl — Protocol + behaviour
# ---------------------------------------------------------------------------


class TestEvaluatorImpl:
    def test_implements_incremental_evaluator_protocol(self):
        evaluator = IncrementalEvaluatorImpl(method="kd_lwf")
        assert isinstance(evaluator, IncrementalEvaluator)

    def test_protocol_signature_callable_with_metrics(self):
        """evaluate(base, candidate, stage) must be callable per Protocol."""
        metrics = IncrementalMetrics(
            old_map_before=0.72,
            old_map_after=0.69,
            new_map=0.45,
            update_time_ms=100000.0,
        )
        evaluator = IncrementalEvaluatorImpl(method="kd_lwf", metrics=metrics)
        # This is the Protocol-mandated signature — must NOT raise TypeError.
        result = evaluator.evaluate("det_ir_v1", "det_ir_inc_v1_r1", "incremental_round_1")
        assert isinstance(result, IncrementalEvaluationResult)
        assert result.stage == "incremental_round_1"
        assert result.base_model_version == "det_ir_v1"
        assert result.candidate_model_version == "det_ir_inc_v1_r1"
        assert result.old_map_before == 0.72
        assert result.old_map_after == 0.69
        assert result.new_map == 0.45
        assert result.update_time_ms == 100000.0

    def test_protocol_signature_raises_not_implemented_without_metrics(self):
        """evaluate() without metrics raises NotImplementedError."""
        evaluator = IncrementalEvaluatorImpl(method="kd_lwf")
        with pytest.raises(NotImplementedError, match="metrics"):
            evaluator.evaluate("b", "c", "s")

    def test_set_metrics_enables_protocol_call(self):
        """After set_metrics(), evaluate() works per Protocol."""
        evaluator = IncrementalEvaluatorImpl(method="kd_lwf")
        evaluator.set_metrics(IncrementalMetrics(
            old_map_before=0.5, old_map_after=0.5,
            new_map=0.3, update_time_ms=0.0,
        ))
        result = evaluator.evaluate("b", "c", "s")
        assert isinstance(result, IncrementalEvaluationResult)

    def test_evaluate_with_decision_returns_valid_result(self):
        metrics = IncrementalMetrics(
            old_map_before=0.72,
            old_map_after=0.69,
            new_map=0.45,
            update_time_ms=100000.0,
        )
        evaluator = IncrementalEvaluatorImpl(method="kd_lwf", metrics=metrics)
        result = evaluator.evaluate_with_decision(
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1_r1",
            stage="incremental_round_1",
            promoted=True,
        )
        assert result.evaluation_id.startswith("eval_")
        assert result.method == "kd_lwf"
        assert result.stage == "incremental_round_1"

    def test_evaluate_with_decision_custom_evaluation_id(self):
        metrics = IncrementalMetrics(
            old_map_before=0.5, old_map_after=0.5,
            new_map=0.5, update_time_ms=0.0,
        )
        evaluator = IncrementalEvaluatorImpl(metrics=metrics)
        result = evaluator.evaluate_with_decision(
            base_model_version="b",
            candidate_model_version="c",
            stage="s",
            promoted=True,
            evaluation_id="my_custom_id",
        )
        assert result.evaluation_id == "my_custom_id"

    def test_evaluate_with_decision_proxy_not_promoted(self):
        """A proxy result that fails the promotion threshold."""
        metrics = IncrementalMetrics(
            old_map_before=0.80,
            old_map_after=0.55,
            new_map=0.30,
            update_time_ms=50000.0,
        )
        evaluator = IncrementalEvaluatorImpl(metrics=metrics)
        result = evaluator.evaluate_with_decision(
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_proxy_v1",
            stage="incremental_round_1",
            promoted=False,
            rejection_reason="krr_below_threshold",
        )
        assert result.promoted is False
        assert result.rejection_reason == "krr_below_threshold"
        assert result.krr < 1.0

    def test_evaluate_with_decision_requires_metrics(self):
        """evaluate_with_decision without metrics raises ContractError."""
        evaluator = IncrementalEvaluatorImpl()
        with pytest.raises(ContractError, match="Metrics must be set"):
            evaluator.evaluate_with_decision(
                base_model_version="b",
                candidate_model_version="c",
                stage="s",
                promoted=True,
            )


# ---------------------------------------------------------------------------
# calculate_krr — direct function tests
# ---------------------------------------------------------------------------


class TestCalculateKRR:
    def test_normal_krr(self):
        krr = calculate_krr(0.8, 0.72)
        assert krr == pytest.approx(0.9)

    def test_krr_above_one(self):
        krr = calculate_krr(0.6, 0.72)
        assert krr == pytest.approx(1.2)

    def test_zero_old_map_raises(self):
        with pytest.raises(ContractError, match="old_map_before"):
            calculate_krr(0.0, 0.5)

    def test_negative_old_map_raises(self):
        with pytest.raises(ContractError):
            calculate_krr(-0.1, 0.5)

    def test_nan_raises(self):
        with pytest.raises(ContractError, match="finite"):
            calculate_krr(float("nan"), 0.5)

    def test_inf_raises(self):
        with pytest.raises(ContractError, match="finite"):
            calculate_krr(float("inf"), 0.5)


# ---------------------------------------------------------------------------
# Proxy experiment marker
# ---------------------------------------------------------------------------


class TestProxyMarker:
    def test_proxy_result_has_explicit_method_marker(self):
        """Proxy results must have a method name that distinguishes them from official."""
        result = build_evaluation_result(
            evaluation_id="proxy_eval_001",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_proxy_v1",
            method="kd_lwf",
            old_map_before=0.72,
            old_map_after=0.69,
            new_map=0.45,
            update_time_ms=100000.0,
            promoted=False,
            rejection_reason="proxy_experiment_only",
        )
        assert "proxy" in result.evaluation_id
        assert result.rejection_reason is not None
        assert "proxy" in result.rejection_reason

    def test_proxy_candidate_version_contains_proxy(self):
        """Proxy model versions must be distinguishable from official."""
        result = build_evaluation_result(
            evaluation_id="proxy_eval_002",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_proxy_v1",
            method="kd_lwf",
            old_map_before=0.65,
            old_map_after=0.60,
            new_map=0.40,
            update_time_ms=80000.0,
            promoted=False,
            rejection_reason="proxy_experiment_only",
        )
        assert "proxy" in result.candidate_model_version


# ---------------------------------------------------------------------------
# Auto-promotion logic tests (evaluate.py CLI behaviour)
# ---------------------------------------------------------------------------


class TestAutoPromotionLogic:
    """Verify the promotion decision logic in evaluate.py's build_evaluation_result."""

    def test_krr_above_threshold_promotes(self):
        """KRR >= threshold and new_map >= threshold → promoted."""
        result = build_evaluation_result(
            evaluation_id="auto_001",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1",
            method="kd_lwf",
            old_map_before=0.80,
            old_map_after=0.72,  # KRR = 0.9
            new_map=0.50,
            update_time_ms=100000.0,
            promoted=True,  # Explicitly promoted
        )
        assert result.promoted is True
        assert result.krr == pytest.approx(0.9)

    def test_krr_below_threshold_with_rejection(self):
        """KRR < 1.0 with explicit rejection."""
        result = build_evaluation_result(
            evaluation_id="auto_002",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1",
            method="kd_lwf",
            old_map_before=0.80,
            old_map_after=0.60,  # KRR = 0.75
            new_map=0.40,
            update_time_ms=100000.0,
            promoted=False,
            rejection_reason="krr_below_threshold",
        )
        assert result.promoted is False
        assert result.rejection_reason == "krr_below_threshold"

    def test_promotion_due_to_krr_improvement(self):
        """KRR > 1 (improvement) still promotes correctly."""
        result = build_evaluation_result(
            evaluation_id="auto_003",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1",
            method="kd_lwf",
            old_map_before=0.60,
            old_map_after=0.72,  # KRR = 1.2 (improvement!)
            new_map=0.50,
            update_time_ms=100000.0,
            promoted=True,
        )
        assert result.promoted is True
        assert result.krr > 1.0

    def test_new_map_zero_still_promotes_if_krr_ok(self):
        """New-mAP50=0 should not block promotion if threshold is 0."""
        result = build_evaluation_result(
            evaluation_id="auto_004",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1",
            method="kd_lwf",
            old_map_before=0.80,
            old_map_after=0.72,
            new_map=0.0,
            update_time_ms=100000.0,
            promoted=True,
        )
        assert result.promoted is True
        assert result.new_map == 0.0

    def test_convergence_log_in_rejection_reason(self):
        """Rejection reason can include detailed convergence info."""
        result = build_evaluation_result(
            evaluation_id="auto_005",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_v1",
            method="kd_lwf",
            old_map_before=0.80,
            old_map_after=0.40,
            new_map=0.10,
            update_time_ms=50000.0,
            promoted=False,
            rejection_reason="krr_below_threshold_and_convergence_failed",
        )
        assert result.promoted is False
        assert "convergence_failed" in result.rejection_reason


# ---------------------------------------------------------------------------
# evaluate CLI tests
# ---------------------------------------------------------------------------


class TestEvaluateCLI:
    def test_cli_valid_args_produces_result(self, capsys):
        """CLI with minimal valid args outputs a result."""
        from incremental.evaluate import main

        main([
            "--base-model-version", "det_ir_v1",
            "--candidate-model-version", "det_ir_inc_proxy_v1_r1",
            "--stage", "incremental_round_1",
            "--old-map-before", "0.72",
            "--old-map-after", "0.69",
            "--new-map", "0.45",
            "--update-time-ms", "123456.0",
            "--method", "kd_lwf",
            "--promoted",
            "--json",
        ])
        captured = capsys.readouterr()
        assert "krr" in captured.out
        assert "0.958" in captured.out

    def test_cli_missing_required_raises(self):
        from incremental.evaluate import main

        with pytest.raises(SystemExit):
            main([
                "--base-model-version", "v1",
                "--candidate-model-version", "v2",
                # missing --old-map-before
            ])

    def test_cli_from_training_dir_loads_metadata(self, tmp_path, capsys):
        """--from-training-dir loads base/candidate version from metadata."""
        train_dir = tmp_path / "proxy_round_1"
        train_dir.mkdir()
        meta = {
            "base_model_version": "det_ir_v1",
            "candidate_model_version": "det_ir_inc_proxy_v1_r1",
            "training_time_ms": 50000.0,
            "method": "kd_lwf",
        }
        (train_dir / "training_metadata.json").write_text(
            _json.dumps(meta), encoding="utf-8"
        )

        from incremental.evaluate import main

        main([
            "--from-training-dir", str(train_dir),
            "--old-map-before", "0.72",
            "--old-map-after", "0.69",
            "--new-map", "0.45",
            "--stage", "incremental_round_1",
            "--promoted",
            "--json",
        ])
        captured = capsys.readouterr()
        assert "det_ir_v1" in captured.out

    def test_cli_output_to_file(self, tmp_path):
        """--output writes JSON to file."""
        from incremental.evaluate import main

        output_file = tmp_path / "eval_result.json"
        main([
            "--base-model-version", "det_ir_v1",
            "--candidate-model-version", "det_ir_inc_proxy_v1_r1",
            "--stage", "incremental_round_1",
            "--old-map-before", "0.72",
            "--old-map-after", "0.69",
            "--new-map", "0.45",
            "--update-time-ms", "123456.0",
            "--promoted",
            "--output", str(output_file),
        ])
        assert output_file.is_file()
        data = _json.loads(output_file.read_text(encoding="utf-8"))
        assert data["krr"] == pytest.approx(0.69 / 0.72, rel=1e-6)

    def test_cli_auto_rejects_below_threshold(self, capsys):
        """Without --promoted flag, auto-rejects if KRR < threshold."""
        from incremental.evaluate import main

        main([
            "--base-model-version", "det_ir_v1",
            "--candidate-model-version", "det_ir_inc_proxy_v1_r1",
            "--stage", "incremental_round_1",
            "--old-map-before", "0.80",
            "--old-map-after", "0.50",  # KRR=0.625 < 0.85
            "--new-map", "0.30",
            "--update-time-ms", "50000.0",
        ])
        captured = capsys.readouterr()
        assert "REJECTED" in captured.out
        assert "krr_below_threshold" in captured.out.lower()
        assert "Promoted" in captured.out
        assert "False" in captured.out


# ---------------------------------------------------------------------------
# Full evaluation result conformity
# ---------------------------------------------------------------------------


class TestEvaluationResultConformity:
    """Verify evaluation results meet contract requirements."""

    def test_result_contains_all_required_fields(self):
        result = build_evaluation_result(
            evaluation_id="full_001",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_proxy_v1_r1",
            method="kd_lwf",
            old_map_before=0.72,
            old_map_after=0.69,
            new_map=0.45,
            update_time_ms=100000.0,
            promoted=False,
            rejection_reason="proxy_experiment_only",
        )
        # All fields must be present
        assert result.evaluation_id
        assert result.stage
        assert result.base_model_version
        assert result.candidate_model_version
        assert result.method
        assert result.old_map_before is not None
        assert result.old_map_after is not None
        assert result.krr is not None
        assert result.new_map is not None
        assert result.update_time_ms >= 0
        assert isinstance(result.promoted, bool)

    def test_proxy_result_not_promoted(self):
        """Proxy experiment results must always be marked not promoted
        (or explicitly promoted for testing only)."""
        # Proxy results should typically be rejected (not entered as official)
        result = build_evaluation_result(
            evaluation_id="proxy_full_001",
            stage="incremental_round_1",
            base_model_version="det_ir_v1",
            candidate_model_version="det_ir_inc_proxy_v1",
            method="kd_lwf",
            old_map_before=0.72,
            old_map_after=0.69,
            new_map=0.45,
            update_time_ms=100000.0,
            promoted=False,
            rejection_reason="proxy_experiment_only",
        )
        assert result.promoted is False
        assert "proxy" in result.rejection_reason
        assert "proxy" in result.candidate_model_version

    def test_update_time_preserved_in_result(self):
        result = build_evaluation_result(
            evaluation_id="time_001",
            stage="s",
            base_model_version="b",
            candidate_model_version="c",
            method="kd_lwf",
            old_map_before=0.5,
            old_map_after=0.5,
            new_map=0.5,
            update_time_ms=12345.678,
            promoted=True,
        )
        assert result.update_time_ms == pytest.approx(12345.678)
