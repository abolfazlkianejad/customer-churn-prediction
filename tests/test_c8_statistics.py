"""Tests for C8 statistical utilities and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from smartpredict.c8_statistics import (
    bootstrap_ci,
    categorical_divergence,
    confusion_counts,
    expected_calibration_error,
    kolmogorov_smirnov,
    paired_bootstrap_delta,
    population_stability_index,
    threshold_sweep,
)


def test_bootstrap_ci_is_deterministic() -> None:
    values = np.arange(20, dtype=float)
    first = bootstrap_ci(values, n_boot=200, seed=7)
    second = bootstrap_ci(values, n_boot=200, seed=7)
    assert first == second
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]


def test_bootstrap_ci_single_value() -> None:
    result = bootstrap_ci([3.0], n_boot=50)
    assert result == {"mean": 3.0, "ci_low": 3.0, "ci_high": 3.0}


def test_bootstrap_ci_rejects_empty_and_nonfinite() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_ci([])
    with pytest.raises(ValueError, match="finite"):
        bootstrap_ci([1.0, np.nan])


def test_paired_bootstrap_delta_uses_matched_observations() -> None:
    a = np.asarray([0.8, 0.7, 0.6, 0.9], dtype=float)
    b = np.asarray([0.7, 0.6, 0.5, 0.8], dtype=float)
    result = paired_bootstrap_delta(a, b, n_boot=200, seed=1)
    assert abs(result["delta_mean"] - 0.1) < 1e-12
    assert result["ci_low"] <= result["delta_mean"] <= result["ci_high"]
    with pytest.raises(ValueError, match="identical shape"):
        paired_bootstrap_delta(a, b[:-1])


def test_expected_calibration_error_and_validation() -> None:
    y = np.asarray([0, 1, 0, 1])
    p = np.asarray([0.1, 0.9, 0.2, 0.8])
    value = expected_calibration_error(y, p, bins=2)
    assert 0.0 <= value <= 1.0
    with pytest.raises(ValueError, match="binary"):
        expected_calibration_error([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError, match="probabilities"):
        expected_calibration_error([0, 1], [1.2, 0.2])


def test_population_stability_index_degenerate_and_deterministic() -> None:
    assert population_stability_index([1, 1, 1], [1, 1, 1]) == 0.0
    first = population_stability_index(np.arange(10), np.arange(10) + 0.5)
    second = population_stability_index(np.arange(10), np.arange(10) + 0.5)
    assert first == second
    assert first >= 0.0


def test_categorical_divergence_validates_input() -> None:
    result = categorical_divergence({"A": 5, "B": 5}, {"A": 4, "B": 6})
    assert 0.0 <= result["js_divergence"] <= 1.0
    with pytest.raises(ValueError, match="mappings"):
        categorical_divergence([1, 2], {"A": 1})


def test_ks_statistic_detects_shift() -> None:
    same = kolmogorov_smirnov(np.arange(20), np.arange(20))
    shifted = kolmogorov_smirnov(np.arange(20), np.arange(20) + 10)
    assert same["statistic"] == 0.0
    assert shifted["statistic"] > same["statistic"]


def test_confusion_counts_and_threshold_sweep() -> None:
    y = np.asarray([0, 0, 1, 1])
    p = np.asarray([0.1, 0.6, 0.4, 0.9])
    assert confusion_counts(y, (p >= 0.5).astype(int)) == (1, 1, 1, 1)
    rows = threshold_sweep(y, p, thresholds=[0.5])
    assert rows[0]["fp"] == 1 and rows[0]["fn"] == 1
    assert rows[0]["predicted_churn_rate"] == 0.5
    with pytest.raises(ValueError, match="Binary"):
        confusion_counts([0, 2], [0, 1])
