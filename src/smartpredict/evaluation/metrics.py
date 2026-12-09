"""Binary classification metrics with explicit edge-case handling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from smartpredict.config.schema import MetricName
from smartpredict.core.exceptions import EvaluationError

LABEL_NAMES = ("negative", "positive")
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0


def _json_value(value: Any) -> Any:
    """Convert numpy scalars and nested containers to JSON-safe values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class EvaluationResult:
    """Structured metrics for one model on one dataset split."""

    model_name: str
    split: str
    metrics: dict[str, float | None]
    confusion: tuple[tuple[int, int], tuple[int, int]]
    classification_report: dict[str, Any]
    n_samples: int
    positive_class: int
    probability_available: bool
    warnings: tuple[str, ...]
    evaluated_at: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the evaluation."""
        return {
            "model_name": self.model_name,
            "split": self.split,
            "metrics": dict(self.metrics),
            "confusion_matrix": [list(row) for row in self.confusion],
            "classification_report": _json_value(self.classification_report),
            "n_samples": self.n_samples,
            "positive_class": self.positive_class,
            "probability_available": self.probability_available,
            "warnings": list(self.warnings),
            "evaluated_at": self.evaluated_at,
        }


@dataclass(frozen=True)
class EvaluationOutput:
    """Evaluation result plus the arrays required by plotting functions."""

    result: EvaluationResult
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray | None


def _validated_binary_vector(values: object, name: str) -> np.ndarray:
    """Validate a one-dimensional binary 0/1 vector without silent coercion."""
    array = np.asarray(values)
    if array.ndim != 1:
        msg = f"{name} must be a one-dimensional array; got shape {array.shape}."
        raise EvaluationError(msg)
    if array.size == 0:
        msg = f"{name} must contain at least one sample."
        raise EvaluationError(msg)
    try:
        numeric = np.asarray(array, dtype=float)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must contain binary numeric labels 0 or 1."
        raise EvaluationError(msg) from exc
    if not np.isfinite(numeric).all() or not np.isin(numeric, [0, 1]).all():
        msg = f"{name} must contain only finite binary labels 0 or 1."
        raise EvaluationError(msg)
    return numeric.astype(int)


def _validated_probabilities(values: object, expected_size: int) -> np.ndarray:
    """Validate positive-class probabilities without silent clipping."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        msg = "Probabilities must be numeric values between 0 and 1."
        raise EvaluationError(msg) from exc
    if array.ndim != 1:
        msg = f"Probabilities must be one-dimensional; got shape {array.shape}."
        raise EvaluationError(msg)
    if array.size != expected_size:
        msg = "Probabilities and labels must contain the same number of samples."
        raise EvaluationError(msg)
    if not np.isfinite(array).all():
        msg = "Probabilities must not contain NaN or infinite values."
        raise EvaluationError(msg)
    if np.any(array < 0.0) or np.any(array > 1.0):
        msg = "Probabilities must be between 0 and 1 for the positive class."
        raise EvaluationError(msg)
    return array


def evaluate_predictions(
    y_true: object,
    y_pred: object,
    y_prob: object | None = None,
    *,
    model_name: str,
    split: str,
) -> EvaluationResult:
    """Compute binary classification metrics from prediction arrays.

    ROC-AUC and probability-based metrics are omitted with an explanatory
    warning when probabilities are unavailable or the true labels contain only
    one class.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        y_prob: Predicted positive-class probabilities, if available.
        model_name: Name recorded in the result.
        split: Dataset split recorded in the result (``validation`` or ``test``).

    Returns:
        Structured evaluation result.

    """
    truth = _validated_binary_vector(y_true, "True labels")
    predictions = _validated_binary_vector(y_pred, "Predicted labels")
    if truth.shape != predictions.shape:
        msg = "True labels and predicted labels must contain the same samples."
        raise EvaluationError(msg)
    warnings: list[str] = []

    probabilities: np.ndarray | None = None
    if y_prob is not None:
        probabilities = _validated_probabilities(y_prob, int(truth.size))

    two_classes = len(np.unique(truth)) == 2
    if probabilities is None:
        warnings.append(
            "Probability predictions are unavailable; probability-based metrics "
            "were skipped."
        )
    elif not two_classes:
        warnings.append(
            "Only one class is present in the true labels; probability-based "
            "ranking metrics were skipped."
        )

    metrics: dict[str, float | None] = {
        MetricName.ACCURACY.value: float(accuracy_score(truth, predictions)),
        MetricName.PRECISION.value: float(
            precision_score(truth, predictions, pos_label=1, zero_division=0)
        ),
        MetricName.RECALL.value: float(
            recall_score(truth, predictions, pos_label=1, zero_division=0)
        ),
        MetricName.F1.value: float(
            f1_score(truth, predictions, pos_label=1, zero_division=0)
        ),
        MetricName.ROC_AUC.value: None,
        MetricName.AVERAGE_PRECISION.value: None,
        MetricName.BRIER_SCORE.value: None,
        MetricName.LOG_LOSS.value: None,
    }

    if probabilities is not None and two_classes:
        metrics[MetricName.ROC_AUC.value] = float(
            roc_auc_score(truth, probabilities)
        )
        metrics[MetricName.AVERAGE_PRECISION.value] = float(
            average_precision_score(truth, probabilities)
        )
        metrics[MetricName.BRIER_SCORE.value] = float(
            brier_score_loss(truth, np.clip(probabilities, 0.0, 1.0))
        )
        clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
        metrics[MetricName.LOG_LOSS.value] = float(
            log_loss(truth, np.column_stack([1.0 - clipped, clipped]), labels=[0, 1])
        )

    matrix = confusion_matrix(truth, predictions, labels=[0, 1])
    report = classification_report(
        truth,
        predictions,
        labels=[0, 1],
        target_names=list(LABEL_NAMES),
        output_dict=True,
        zero_division=0,
    )
    return EvaluationResult(
        model_name=model_name,
        split=split,
        metrics=metrics,
        confusion=(
            (int(matrix[0, 0]), int(matrix[0, 1])),
            (int(matrix[1, 0]), int(matrix[1, 1])),
        ),
        classification_report=report,
        n_samples=int(truth.size),
        positive_class=1,
        probability_available=probabilities is not None,
        warnings=tuple(warnings),
        evaluated_at=datetime.now(tz=UTC).isoformat(),
    )


def calibration_summary(
    y_true: object,
    y_prob: object,
    *,
    bins: int = 5,
) -> dict[str, Any]:
    """Summarize calibration of positive-class probabilities.

    Equal-width bins are used because they remain interpretable with small
    evaluation splits. The result is descriptive evidence, not a claim that the
    model is calibrated.
    """
    if not isinstance(bins, int) or bins < 2:
        msg = "Calibration bins must be an integer of at least 2."
        raise EvaluationError(msg)
    truth = _validated_binary_vector(y_true, "True labels")
    scores = _validated_probabilities(y_prob, int(truth.size))
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (scores >= lower) & (scores < upper if upper < 1.0 else scores <= upper)
        count = int(mask.sum())
        rows.append(
            {
                "bin": f"[{lower:.2f}, {upper:.2f}]",
                "count": count,
                "mean_predicted_probability": (
                    float(scores[mask].mean()) if count else None
                ),
                "observed_positive_rate": (
                    float(truth[mask].mean()) if count else None
                ),
            }
        )
    populated = [row for row in rows if row["count"] > 0]
    gaps = [
        abs(row["mean_predicted_probability"] - row["observed_positive_rate"])
        for row in populated
        if row["mean_predicted_probability"] is not None
        and row["observed_positive_rate"] is not None
    ]
    return {
        "brier_score": float(brier_score_loss(truth, scores)),
        "bins": rows,
        "max_absolute_gap": float(max(gaps)) if gaps else None,
        "note": (
            "Descriptive calibration diagnostics with equal-width bins; bins "
            "with few samples are unstable and no calibration model was fitted."
        ),
    }


def roc_points(
    y_true: object, y_prob: object
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return validated ROC curve coordinates when the inputs are informative."""
    truth = _validated_binary_vector(y_true, "True labels")
    scores = _validated_probabilities(y_prob, int(truth.size))
    if len(np.unique(truth)) != 2:
        return None
    false_positive, true_positive, _ = roc_curve(truth, scores)
    return false_positive, true_positive


def precision_recall_points(
    y_true: object, y_prob: object
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return validated precision-recall coordinates when inputs are valid."""
    truth = _validated_binary_vector(y_true, "True labels")
    scores = _validated_probabilities(y_prob, int(truth.size))
    if len(np.unique(truth)) != 2:
        return None
    precision, recall, _ = precision_recall_curve(truth, scores)
    return precision, recall
