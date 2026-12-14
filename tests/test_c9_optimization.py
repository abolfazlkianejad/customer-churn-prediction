# ruff: noqa: D103, E501
"""Regression tests for C9 optimization helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.c9_optimization as c9  # noqa: E402

from smartpredict.c9_features import C9Preprocessor  # noqa: E402


def test_model_factory_uses_valid_model_specific_params() -> None:
    logistic = c9.build_model("logistic", {"max_iter": 100, "solver": "lbfgs"})
    assert logistic.max_iter == 100
    with pytest.raises(TypeError):
        c9.build_model("logistic", {"objective": "binary:logistic"})


def test_best_f1_threshold_is_deterministic() -> None:
    y = np.asarray([0, 0, 1, 1, 0, 1])
    p = np.asarray([0.1, 0.3, 0.4, 0.8, 0.2, 0.9])
    first = c9.best_f1_threshold(y, p)
    second = c9.best_f1_threshold(y, p)
    assert first == second
    assert 0.05 <= first["threshold"] <= 0.95


def test_policy_thresholds_reflect_cost_assumptions() -> None:
    y = np.asarray([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0.05, 0.65, 50), np.linspace(0.35, 0.95, 50)])
    equal = c9.policy_threshold(y, p, "equal")
    fn_heavy = c9.policy_threshold(y, p, "fn_x4")
    fp_heavy = c9.policy_threshold(y, p, "fp_x4")
    assert fn_heavy["threshold"] < equal["threshold"] < fp_heavy["threshold"]


def test_calibration_returns_finite_bounded_probabilities() -> None:
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    p = np.asarray([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.45, 0.55])
    for method in ("platt", "isotonic"):
        calibrated = c9.calibrate_probabilities(y, p, method)
        assert calibrated.shape == p.shape
        assert np.isfinite(calibrated).all()
        assert ((calibrated >= 0) & (calibrated <= 1)).all()


def test_oof_uses_fresh_preprocessor_per_fold() -> None:
    frame, y, _ = c9.c8v.load_data()
    X = frame.head(150).reset_index(drop=True)
    target = y[:150]
    splits = list(
        StratifiedKFold(
            n_splits=c9.N_SPLITS, shuffle=True, random_state=c9.SEED
        ).split(X, target)
    )
    calls: list[int] = []

    def factory() -> C9Preprocessor:
        calls.append(1)
        return C9Preprocessor(groups=())

    run = c9.oof_with_selection(
        "logistic", factory, {"max_iter": 100}, X, target, splits
    )
    assert len(calls) == c9.N_SPLITS
    assert run["probabilities"].shape == (1, len(X))


def test_candidate_bundle_has_no_test_metrics() -> None:
    path = ROOT / "artifacts" / "c9" / "candidate_bundle" / "reports" / "final_test_report.json"
    if not path.is_file():
        pytest.skip("C9 candidate bundle not generated yet")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["test"]["evaluated"] is False
    assert payload["test"]["metrics"] == {}
