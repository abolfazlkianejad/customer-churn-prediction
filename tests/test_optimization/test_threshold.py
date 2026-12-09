"""Synthetic tests for validation-only threshold metrics and selection."""

from __future__ import annotations

import numpy as np
import pytest

from smartpredict.config.schema import ThresholdCriterion
from smartpredict.core.exceptions import OptimizationError
from smartpredict.optimization.threshold import (
    BASELINE_THRESHOLD,
    SUPPORTED_THRESHOLD_REPORT_SCHEMA_VERSIONS,
    THRESHOLD_REPORT_SCHEMA_VERSION,
    ThresholdConfig,
    analyze_thresholds,
)


def test_threshold_metrics_are_calculated_at_baseline() -> None:
    """All requested metrics are computed for the preserved 0.5 cutoff."""
    config = ThresholdConfig(minimum=0.1, maximum=0.9, step=0.1)
    result = analyze_thresholds(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.4, 0.6, 0.9]),
        config,
    )

    assert result.baseline.threshold == BASELINE_THRESHOLD
    assert result.source_split == "validation"
    assert result.baseline.precision == 1.0
    assert result.baseline.recall == 1.0
    assert result.baseline.f1 == 1.0
    assert result.baseline.accuracy == 1.0
    assert result.baseline.specificity == 1.0
    assert result.to_dict()["baseline_metrics"]["threshold"] == 0.5


def test_selection_respects_configured_business_criterion() -> None:
    """Recall and F1 criteria can select different synthetic thresholds."""
    truth = np.asarray([0, 0, 0, 0, 0, 0, 1, 1])
    scores = np.asarray([0.2, 0.3, 0.4, 0.79, 0.6, 0.7, 0.5, 0.9])

    recall_result = analyze_thresholds(
        truth,
        scores,
        ThresholdConfig(criterion=ThresholdCriterion.RECALL),
    )
    f1_result = analyze_thresholds(
        truth,
        scores,
        ThresholdConfig(criterion=ThresholdCriterion.F1),
    )

    assert recall_result.selected.threshold == 0.5
    assert recall_result.selected.recall == 1.0
    assert f1_result.selected.threshold == 0.9
    assert f1_result.selected.recall == 0.5
    assert recall_result.selected.threshold != f1_result.selected.threshold


def test_unattainable_constraint_falls_back_explicitly() -> None:
    """Impossible business constraints are reported rather than silently ignored."""
    result = analyze_thresholds(
        np.asarray([0, 1]),
        np.asarray([0.9, 0.1]),
        ThresholdConfig(min_precision=0.8),
    )

    assert result.fallback_used is True
    assert result.eligible_count == len(result.rows)
    assert "constraints" in result.note


def test_invalid_probabilities_are_rejected() -> None:
    """Non-probability scores never enter threshold selection."""
    with pytest.raises(OptimizationError, match="finite values between 0 and 1"):
        analyze_thresholds(
            np.asarray([0, 1]),
            np.asarray([0.2, 1.4]),
            ThresholdConfig(),
        )

    with pytest.raises(OptimizationError, match="equal-length"):
        analyze_thresholds(
            np.asarray([0, 1]),
            np.asarray([0.2]),
            ThresholdConfig(),
        )


def test_expected_cost_criterion_selects_the_cheapest_validation_cutoff() -> None:
    """An explicitly illustrative cost pair can drive selection when requested."""
    truth = np.asarray([0, 0, 0, 1, 0, 1, 1, 1])
    scores = np.asarray([0.1, 0.4, 0.6, 0.5, 0.8, 0.3, 0.7, 0.9])
    config = ThresholdConfig(
        criterion=ThresholdCriterion.EXPECTED_COST,
        false_positive_cost=1.0,
        false_negative_cost=4.0,
        cost_basis="illustrative_only",
    )

    result = analyze_thresholds(truth, scores, config)
    payload = result.to_dict()

    assert payload["business_costs"]["basis"] == "illustrative_only"
    assert payload["criterion"] == "expected_cost"
    assert result.selected.threshold == pytest.approx(0.3)
    assert result.selected.expected_cost_per_record == pytest.approx(0.375)
    assert result.baseline.expected_cost_per_record == pytest.approx(0.75)
    assert result.selected.selection_score == pytest.approx(-0.375)
    assert payload["baseline_vs_selected"]["expected_cost_delta_per_record"] == (
        pytest.approx(-0.375)
    )


def test_threshold_report_discloses_error_counts_and_baseline_comparison() -> None:
    """Reports expose the FP/FN evidence behind a threshold choice."""
    result = analyze_thresholds(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.4, 0.6, 0.9]),
        ThresholdConfig(minimum=0.1, maximum=0.9, step=0.1),
    )
    payload = result.to_dict()

    assert payload["schema_version"] == THRESHOLD_REPORT_SCHEMA_VERSION
    assert payload["selected_metrics"]["false_positives"] == 0
    assert payload["selected_metrics"]["false_negatives"] == 0
    assert payload["baseline_vs_selected"]["precision_delta"] == 0.0
    assert payload["business_costs"]["basis"] == "not_provided"


def test_threshold_report_uses_exact_schema_and_required_fields() -> None:
    """The additive threshold evidence is versioned and always present."""
    result = analyze_thresholds(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.4, 0.6, 0.9]),
        ThresholdConfig(minimum=0.1, maximum=0.9, step=0.1),
    )
    payload = result.to_dict()

    assert payload["schema_version"] == "1.1"
    assert payload["schema_version"] in SUPPORTED_THRESHOLD_REPORT_SCHEMA_VERSIONS
    required = {
        "schema_version",
        "source_split",
        "criterion",
        "weights",
        "constraints",
        "business_costs",
        "baseline_threshold",
        "selected_threshold",
        "selected_metrics",
        "baseline_metrics",
        "baseline_vs_selected",
        "eligible_thresholds",
        "fallback_used",
        "thresholds",
        "generated_at",
        "note",
    }
    assert required <= set(payload)
    metric_fields = {
        "false_positives",
        "false_negatives",
        "expected_cost_per_record",
        "selection_score",
        "eligible",
    }
    assert metric_fields <= set(payload["selected_metrics"])
    assert metric_fields <= set(payload["baseline_metrics"])


def test_score_ties_are_broken_toward_the_higher_threshold() -> None:
    """Deterministic tie handling avoids arbitrary grid-order selection."""
    result = analyze_thresholds(
        np.asarray([0, 0]),
        np.asarray([0.1, 0.2]),
        ThresholdConfig(criterion=ThresholdCriterion.SPECIFICITY),
    )

    assert result.selected.threshold == 0.95
    assert result.selected.specificity == 1.0


def test_non_binary_labels_are_rejected() -> None:
    """Threshold analysis rejects labels outside the binary contract."""
    with pytest.raises(OptimizationError, match="binary values"):
        analyze_thresholds(
            np.asarray([0, 2]), np.asarray([0.2, 0.8]), ThresholdConfig()
        )
