"""Tests for evaluation metrics and edge cases."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from smartpredict.config.schema import MetricName
from smartpredict.core.exceptions import EvaluationError
from smartpredict.evaluation.metrics import calibration_summary, evaluate_predictions
from smartpredict.evaluation.service import evaluate_model
from smartpredict.models.prediction import binary_targets


def test_evaluate_predictions_computes_all_core_metrics() -> None:
    """Core metrics and matrix use the positive class consistently."""
    truth = np.array([0, 0, 1, 1, 0, 1])
    predicted = np.array([0, 1, 1, 1, 0, 0])
    probabilities = np.array([0.1, 0.6, 0.8, 0.9, 0.2, 0.4])

    result = evaluate_predictions(
        truth,
        predicted,
        probabilities,
        model_name="logistic_regression",
        split="validation",
    )
    assert result.metrics[MetricName.ACCURACY.value] == 4 / 6
    assert result.metrics[MetricName.PRECISION.value] == 2 / 3
    assert result.metrics[MetricName.RECALL.value] == 2 / 3
    assert result.metrics[MetricName.ROC_AUC.value] is not None
    assert result.confusion == ((2, 1), (1, 2))
    assert result.classification_report["positive"]["f1-score"] == 2 / 3
    assert result.probability_available is True


def test_roc_auc_is_skipped_without_probabilities() -> None:
    """Models without predict_proba yield a clear warning, not a crash."""
    result = evaluate_predictions(
        [0, 1, 1, 0], [0, 1, 0, 0], model_name="tree", split="test"
    )
    assert result.metrics[MetricName.ROC_AUC.value] is None
    assert result.probability_available is False
    assert any("Probability predictions" in item for item in result.warnings)


def test_roc_auc_is_skipped_for_single_class() -> None:
    """ROC-AUC is undefined when only one true class is present."""
    result = evaluate_predictions(
        [1, 1, 1], [1, 1, 0], [0.6, 0.7, 0.4], model_name="m", split="test"
    )
    assert result.metrics[MetricName.ROC_AUC.value] is None
    assert any("one class" in item for item in result.warnings)


def test_invalid_probabilities_are_rejected() -> None:
    """NaN probabilities fail loudly instead of silently changing the report."""
    with pytest.raises(EvaluationError, match="finite"):
        evaluate_predictions(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, np.nan, 0.2, 0.8],
            model_name="m",
            split="test",
        )


def test_binary_targets_supports_raw_labels_and_encoded_values() -> None:
    """Target conversion handles configured labels and encoded integers."""
    np.testing.assert_array_equal(
        binary_targets(["Yes", "No", "Yes"], "Yes"), np.array([1, 0, 1])
    )
    np.testing.assert_array_equal(
        binary_targets([1, 0, 1], "Yes"), np.array([1, 0, 1])
    )


def test_evaluate_model_without_predict_proba() -> None:
    """A model exposing only predict can still be evaluated."""

    class LabelOnlyModel:
        """Minimal classifier without probability predictions."""

        def predict(self, features: Any) -> np.ndarray:
            """Return fixed labels."""
            return np.asarray(features).reshape(-1)

    output = evaluate_model(
        LabelOnlyModel(),
        np.array([[0], [1], [1], [0]]),
        ["No", "Yes", "Yes", "No"],
        model_name="label_only",
        split="test",
        positive_label="Yes",
    )
    assert output.y_prob is None
    assert output.result.metrics[MetricName.ROC_AUC.value] is None


def test_evaluation_result_is_json_serializable() -> None:
    """Reports can be written directly as JSON payloads."""
    result = evaluate_predictions(
        [0, 1, 0, 1], [0, 1, 1, 1], [0.2, 0.7, 0.6, 0.9],
        model_name="m", split="validation"
    )
    payload = result.to_dict()
    assert isinstance(payload["confusion_matrix"], list)
    assert isinstance(payload["classification_report"]["positive"], dict)


@pytest.mark.parametrize(
    "labels",
    ([0, 1, 2], [0, np.nan, 1], [[0, 1]]),
)
def test_invalid_binary_labels_are_rejected(labels: Any) -> None:
    """Malformed labels never silently enter a confusion matrix."""
    with pytest.raises(EvaluationError, match="binary|one-dimensional"):
        evaluate_predictions(
            labels, [0, 1, 0], model_name="m", split="test"
        )


@pytest.mark.parametrize(
    ("probabilities", "message"),
    (
        ([0.1, 1.4, 0.3], "between 0 and 1"),
        ([0.1, np.inf, 0.3], "finite"),
        ([0.1, 0.2], "same number"),
    ),
)
def test_invalid_probability_vectors_are_rejected(
    probabilities: Any, message: str
) -> None:
    """Probability arrays must be finite, bounded, and sample-aligned."""
    with pytest.raises(EvaluationError, match=message):
        evaluate_predictions(
            [0, 1, 0], [0, 1, 0], probabilities, model_name="m", split="test"
        )


class _ProbabilityModel:
    """Minimal classifier whose score equals the single input feature."""

    classes_ = np.array([0, 1])

    def predict(self, features: Any) -> np.ndarray:
        """Return hard labels at the conventional 0.5 cutoff."""
        scores = np.asarray(features, dtype=float).reshape(-1)
        return (scores >= 0.5).astype(int)

    def predict_proba(self, features: Any) -> np.ndarray:
        """Return positive-class probabilities derived from the input."""
        scores = np.asarray(features, dtype=float).reshape(-1)
        return np.column_stack((1.0 - scores, scores))


def test_evaluate_model_threshold_changes_labels_but_not_ranking_metrics() -> None:
    """The locked cutoff affects confusion metrics but not ROC-AUC."""
    features = np.array([[0.1], [0.4], [0.6], [0.9]])
    targets = ["No", "No", "Yes", "Yes"]

    baseline = evaluate_model(
        _ProbabilityModel(),
        features,
        targets,
        model_name="m",
        split="test",
        positive_label="Yes",
        decision_threshold=0.5,
    )
    strict = evaluate_model(
        _ProbabilityModel(),
        features,
        targets,
        model_name="m",
        split="test",
        positive_label="Yes",
        decision_threshold=0.8,
    )

    np.testing.assert_array_equal(baseline.y_pred, [0, 0, 1, 1])
    np.testing.assert_array_equal(strict.y_pred, [0, 0, 0, 1])
    assert (
        baseline.result.metrics[MetricName.ROC_AUC.value]
        == strict.result.metrics[MetricName.ROC_AUC.value]
    )
    assert baseline.result.metrics[MetricName.ACCURACY.value] == 1.0
    assert strict.result.metrics[MetricName.ACCURACY.value] == 0.75


def test_calibration_summary_reports_populated_bins() -> None:
    """Calibration diagnostics are descriptive and JSON-safe."""
    summary = calibration_summary(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], bins=2
    )

    assert summary["brier_score"] == pytest.approx(0.025)
    assert [row["count"] for row in summary["bins"]] == [2, 2]
    assert summary["max_absolute_gap"] == pytest.approx(0.15)
    assert "no calibration model was fitted" in summary["note"]
