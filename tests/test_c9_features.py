# ruff: noqa: D103, E501
"""Software tests for C9 targeted feature transformations."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smartpredict.c9_features import (
    ALL_C9_GROUPS,
    C9_NUMERIC,
    C9Preprocessor,
    add_c9_features,
    feature_columns_c9,
)


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "customerID": "C-1",
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": "12",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": "70",
        "TotalCharges": "840",
        "Churn": "No",
    }
    row.update(overrides)
    return row


def test_c9_features_are_target_independent() -> None:
    frame = pd.DataFrame([_row(), _row(Churn="Yes")])
    first = add_c9_features(frame)
    flipped = frame.copy()
    flipped["Churn"] = flipped["Churn"].map({"No": "Yes", "Yes": "No"})
    second = add_c9_features(flipped)
    pd.testing.assert_frame_equal(first[list(C9_NUMERIC)], second[list(C9_NUMERIC)])


def test_zero_tenure_and_missing_charges_are_safe() -> None:
    frame = pd.DataFrame([_row(tenure="0", TotalCharges=" ")])
    result = add_c9_features(frame)
    assert np.isfinite(result["tenure_log"]).all()
    assert np.isfinite(result["monthly_per_tenure"]).all()
    assert result.loc[0, "total_charges_filled"] == 0.0
    assert np.isfinite(result[list(C9_NUMERIC)].to_numpy(dtype=float)).all()


def test_contract_service_hypotheses_are_deterministic() -> None:
    frame = pd.DataFrame([_row()])
    result = add_c9_features(frame)
    assert result.loc[0, "m2m_fiber_no_security"] == 1
    assert result.loc[0, "m2m_electronic_paperless"] == 1
    assert result.loc[0, "fiber_no_support_no_security"] == 1


def test_feature_columns_are_unique_and_exclude_identity() -> None:
    numeric, categorical = feature_columns_c9(ALL_C9_GROUPS)
    assert len(numeric) == len(set(numeric))
    assert not (set(numeric) & set(categorical))
    assert all(column in numeric for column in C9_NUMERIC)
    assert "customerID" not in numeric + categorical
    assert "Churn" not in numeric + categorical


def test_preprocessor_fit_transform_parity_and_unknown_category() -> None:
    frame = pd.DataFrame([_row(), _row(InternetService="Unknown")])
    processor = C9Preprocessor(groups=ALL_C9_GROUPS).fit(frame)
    first = processor.transform(frame)
    second = processor.transform(frame)
    np.testing.assert_allclose(first, second)
    assert np.isfinite(first).all()
    assert len(processor.get_feature_names_out()) == first.shape[1]


def test_catboost_feature_count_survives_serialization() -> None:
    try:
        import joblib

        from smartpredict.c9_features import C9CatBoostClassifier
    except ImportError:
        pytest.skip("CatBoost is not installed")
    if C9CatBoostClassifier is None:
        pytest.skip("CatBoost is not installed")
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 6)))
    target = np.asarray([0, 1] * 20)
    model = C9CatBoostClassifier(
        iterations=5, verbose=False, allow_writing_files=False
    ).fit(frame, target)
    path = Path(tempfile.gettempdir()) / "c9_catboost_roundtrip.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    assert restored.n_features_in_ == frame.shape[1]
    assert restored.predict_proba(frame.head(2)).shape == (2, 2)


def test_unknown_group_raises() -> None:
    try:
        feature_columns_c9(("not_a_group",))
    except ValueError as exc:
        assert "Unknown feature groups" in str(exc)
    else:
        raise AssertionError("unknown group should raise")
