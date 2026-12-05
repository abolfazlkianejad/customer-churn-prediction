"""Shared schema for isolated final-test reports.

Both the training workflow and the explicit audit re-score write the same
top-level document. Keeping the builder in one module prevents the two entry
points from drifting into incompatible schemas.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from smartpredict.config.schema import MetricName
from smartpredict.evaluation.metrics import EvaluationResult

FINAL_TEST_REPORT_SCHEMA_VERSION = "1.0"
THRESHOLD_DEPENDENT_METRICS: tuple[str, ...] = (
    MetricName.ACCURACY.value,
    MetricName.PRECISION.value,
    MetricName.RECALL.value,
    MetricName.F1.value,
)
THRESHOLD_INDEPENDENT_METRICS: tuple[str, ...] = (
    MetricName.ROC_AUC.value,
    MetricName.AVERAGE_PRECISION.value,
    MetricName.BRIER_SCORE.value,
    MetricName.LOG_LOSS.value,
)


def metric_groups(
    result: EvaluationResult,
) -> dict[str, dict[str, float | None]]:
    """Separate cutoff-dependent metrics from ranking/probability metrics."""
    return {
        "threshold_dependent": {
            name: result.metrics.get(name) for name in THRESHOLD_DEPENDENT_METRICS
        },
        "threshold_independent": {
            name: result.metrics.get(name) for name in THRESHOLD_INDEPENDENT_METRICS
        },
    }


def build_final_test_report(
    *,
    selected_model: str,
    decision_threshold: float,
    test_result: EvaluationResult,
    note: str,
    policy_note: str,
    primary_selection_metric: str | None = None,
    optimization_direction: str | None = None,
    validation_result: EvaluationResult | None = None,
    generalization: Mapping[str, Any] | None = None,
    calibration: Mapping[str, Any] | None = None,
    evaluated_at: str | None = None,
    audit_note: str | None = None,
) -> dict[str, Any]:
    """Build the single final-test report document used by every writer.

    Args:
        selected_model: Name of the validation-selected model.
        decision_threshold: Locked positive-class decision threshold.
        test_result: Metrics computed once on the isolated test split.
        note: Top-level explanation of the evaluation policy.
        policy_note: Explanation attached to the decision-policy section.
        primary_selection_metric: Metric used to select the model.
        optimization_direction: Configured direction for the selection metric.
        validation_result: Optional validation metrics for the selected model.
        generalization: Optional train-versus-validation diagnostics.
        calibration: Optional calibration summary.
        evaluated_at: Timestamp of the report generation.
        audit_note: Optional note for an explicit audit re-score.

    Returns:
        JSON-serializable final-test report.

    """
    test_groups = metric_groups(test_result)
    groups: dict[str, dict[str, float | None]] = {
        "test_threshold_dependent": test_groups["threshold_dependent"],
        "test_threshold_independent": test_groups["threshold_independent"],
    }
    if validation_result is not None:
        validation_groups = metric_groups(validation_result)
        groups["validation_threshold_dependent"] = validation_groups[
            "threshold_dependent"
        ]
        groups["validation_threshold_independent"] = validation_groups[
            "threshold_independent"
        ]

    return {
        "schema_version": FINAL_TEST_REPORT_SCHEMA_VERSION,
        "selected_model": selected_model,
        "selection_split": "validation",
        "primary_selection_metric": primary_selection_metric,
        "optimization_direction": optimization_direction,
        "decision_policy": {
            "decision_threshold": float(decision_threshold),
            "threshold_selection_split": "validation",
            "threshold_changed_after_test_evaluation": False,
            "note": policy_note,
        },
        "metric_groups": groups,
        "generalization": dict(generalization) if generalization is not None else {},
        "calibration": dict(calibration) if calibration is not None else None,
        "note": note,
        "audit_note": audit_note,
        "validation": (
            validation_result.to_dict() if validation_result is not None else None
        ),
        "test": test_result.to_dict(),
        "evaluated_at": evaluated_at or test_result.evaluated_at,
    }
