"""Evaluation orchestration for fitted classifiers."""

from __future__ import annotations

import numpy as np
from sklearn.base import ClassifierMixin

from smartpredict.core.exceptions import EvaluationError
from smartpredict.evaluation.metrics import EvaluationOutput, evaluate_predictions

DEFAULT_DECISION_THRESHOLD = 0.5


def evaluate_model(
    model: ClassifierMixin,
    features: np.ndarray,
    raw_target: object,
    *,
    model_name: str,
    split: str,
    positive_label: str,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> EvaluationOutput:
    """Evaluate a fitted model using one explicit decision policy.

    Positive-class probabilities determine labels whenever available, so the
    reported confusion matrix and threshold-dependent metrics always match the
    deployed threshold. Ranking and probability metrics remain independent of
    the cutoff.

    Args:
        model: Fitted classifier.
        features: Preprocessed feature matrix for the split.
        raw_target: Original target labels for the split.
        model_name: Model name recorded in the report.
        split: Split label, used to distinguish validation from test results.
        positive_label: Configured positive-class label.
        decision_threshold: Locked probability cutoff for churn labels.

    Returns:
        Evaluation result and the arrays used for plotting.

    Raises:
        EvaluationError: If the threshold is invalid or cannot be applied.

    """
    if isinstance(decision_threshold, bool) or not isinstance(
        decision_threshold, (int, float)
    ):
        msg = "Decision threshold must be a number between 0 and 1."
        raise EvaluationError(msg)
    threshold = float(decision_threshold)
    if not 0.0 <= threshold <= 1.0:
        msg = "Decision threshold must be between 0 and 1."
        raise EvaluationError(msg)

    # Imported lazily to avoid a package-level import cycle:
    # evaluation.service -> models.prediction -> models.__init__ ->
    # models.pipeline -> evaluation.service.
    from smartpredict.models.prediction import (  # noqa: PLC0415
        binary_targets,
        generate_predictions,
    )

    y_true = binary_targets(raw_target, positive_label)
    predictions = generate_predictions(model, features)
    if predictions.probabilities is not None:
        y_pred = (
            np.asarray(predictions.probabilities, dtype=float) >= threshold
        ).astype(int)
    else:
        if threshold != DEFAULT_DECISION_THRESHOLD:
            msg = "A non-default decision threshold requires positive probabilities."
            raise EvaluationError(msg)
        y_pred = np.asarray(predictions.labels, dtype=int)

    result = evaluate_predictions(
        y_true,
        y_pred,
        predictions.probabilities,
        model_name=model_name,
        split=split,
    )
    return EvaluationOutput(
        result=result,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=predictions.probabilities,
    )
