"""Statistical utilities for C8 validation and reliability analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def _finite_vector(values: Any, name: str) -> np.ndarray:
    """C8 helper function."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        msg = f"{name} must be a non-empty one-dimensional array."
        raise ValueError(msg)
    if not np.isfinite(array).all():
        msg = f"{name} must contain only finite values."
        raise ValueError(msg)
    return array


def bootstrap_ci(
    values: Any,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean of a finite numeric vector."""
    array = _finite_vector(values, "values")
    if n_boot < 2 or not 0 < alpha < 1:
        msg = "n_boot must be >= 2 and alpha must be between 0 and 1."
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    if array.size == 1:
        value = float(array[0])
        return {"mean": value, "ci_low": value, "ci_high": value}
    indices = rng.integers(0, array.size, size=(n_boot, array.size))
    means = array[indices].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "ci_low": float(np.percentile(means, 100 * alpha / 2)),
        "ci_high": float(np.percentile(means, 100 * (1 - alpha / 2))),
    }


def paired_bootstrap_delta(
    first: Any,
    second: Any,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for mean(first - second) on matched observations."""
    a = _finite_vector(first, "first")
    b = _finite_vector(second, "second")
    if a.shape != b.shape:
        msg = "Paired vectors must have identical shape."
        raise ValueError(msg)
    deltas = a - b
    result = bootstrap_ci(deltas, n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "delta_mean": result["mean"],
        "ci_low": result["ci_low"],
        "ci_high": result["ci_high"],
    }


def expected_calibration_error(
    y_true: Any,
    probabilities: Any,
    *,
    bins: int = 10,
) -> float:
    """10-bin weighted ECE: sum_k (n_k/n) * |mean(p_k) - mean(y_k)|."""
    y = _finite_vector(y_true, "y_true")
    p = _finite_vector(probabilities, "probabilities")
    if y.shape != p.shape or bins < 2:
        msg = "Inputs must match in shape and bins must be >= 2."
        raise ValueError(msg)
    if not np.isin(y, [0, 1]).all() or np.any(p < 0) or np.any(p > 1):
        msg = "Labels must be binary and probabilities in [0, 1]."
        raise ValueError(msg)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for index in range(bins):
        mask = (p >= edges[index]) & (
            p < edges[index + 1] if index < bins - 1 else p <= edges[index + 1]
        )
        if mask.any():
            total += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(total)


def population_stability_index(
    expected: Any,
    actual: Any,
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """PSI for numeric distributions using quintile-like equal-width bins."""
    exp = _finite_vector(expected, "expected")
    act = _finite_vector(actual, "actual")
    if bins < 2 or epsilon <= 0:
        msg = "bins must be >= 2 and epsilon must be positive."
        raise ValueError(msg)
    low = min(float(exp.min()), float(act.min()))
    high = max(float(exp.max()), float(act.max()))
    if low == high:
        return 0.0
    edges = np.linspace(low, high, bins + 1)
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_share = (exp_counts + epsilon) / (exp_counts.sum() + epsilon * bins)
    act_share = (act_counts + epsilon) / (act_counts.sum() + epsilon * bins)
    return float(np.sum((act_share - exp_share) * np.log(act_share / exp_share)))


def categorical_divergence(expected: Any, actual: Any) -> dict[str, float]:
    """Jensen-Shannon divergence between normalized categorical counts."""
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        msg = "expected and actual must be categorical count mappings."
        raise ValueError(msg)
    keys = sorted(set(expected) | set(actual))
    e = np.asarray([float(expected.get(key, 0)) for key in keys], dtype=float)
    a = np.asarray([float(actual.get(key, 0)) for key in keys], dtype=float)
    if e.sum() <= 0 or a.sum() <= 0:
        return {"js_divergence": 0.0}
    e = e / e.sum()
    a = a / a.sum()
    midpoint = (e + a) / 2

    def kl(p: np.ndarray, q: np.ndarray) -> float:
        """C8 helper function."""
        mask = p > 0
        return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))

    value = 0.5 * kl(e, midpoint) + 0.5 * kl(a, midpoint)
    return {"js_divergence": value}


def kolmogorov_smirnov(expected: Any, actual: Any) -> dict[str, float]:
    """Two-sample KS statistic and p-value for numeric distributions."""
    exp = _finite_vector(expected, "expected")
    act = _finite_vector(actual, "actual")
    result = stats.ks_2samp(exp, act)
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def threshold_sweep(
    y_true: Any,
    probabilities: Any,
    *,
    thresholds: Any = None,
) -> list[dict[str, Any]]:
    """Threshold-dependent confusion counts without fabricating business costs."""
    y = _finite_vector(y_true, "y_true")
    p = _finite_vector(probabilities, "probabilities")
    if y.shape != p.shape:
        msg = "Labels and probabilities must match in shape."
        raise ValueError(msg)
    grid = np.asarray(
        thresholds if thresholds is not None else np.arange(0.05, 0.96, 0.01),
        dtype=float,
    )
    rows: list[dict[str, Any]] = []
    for threshold in grid:
        pred = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_counts(y, pred)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "predicted_churn_rate": float(pred.mean()),
            }
        )
    return rows


def confusion_counts(y_true: Any, predictions: Any) -> tuple[int, int, int, int]:
    """Return TN, FP, FN, TP for binary 0/1 vectors."""
    y = _finite_vector(y_true, "y_true")
    pred = _finite_vector(predictions, "predictions")
    if (
        y.shape != pred.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isin(pred, [0, 1]).all()
    ):
        msg = "Binary vectors must match in shape and contain only 0/1."
        raise ValueError(msg)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    return tn, fp, fn, tp
