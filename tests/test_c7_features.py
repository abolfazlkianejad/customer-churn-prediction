"""Software tests for C7 feature engineering and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smartpredict.c7_features import (
    ALL_C7_GROUPS,
    C7_NUMERIC,
    C7Preprocessor,
    add_c7_features,
    feature_columns_c7,
)


def _row(**overrides: object) -> dict[str, object]:
    """C7 helper function."""
    row: dict[str, object] = {
        "customerID": "C-1",
        "gender": "Female",
        "SeniorCitizen": "1",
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
        "MonthlyCharges": "90",
        "TotalCharges": "1080",
        "Churn": "No",
    }
    row.update(overrides)
    return row


def test_c7_features_are_target_independent() -> None:
    """C7 helper function."""
    frame = pd.DataFrame([_row(), _row(Churn="Yes")])
    result = add_c7_features(frame)

    flipped = frame.copy()
    flipped["Churn"] = flipped["Churn"].map({"No": "Yes", "Yes": "No"})
    other = add_c7_features(flipped)
    columns = list(C7_NUMERIC)
    pd.testing.assert_frame_equal(result[columns], other[columns])


def test_c7_features_are_deterministic_and_finite() -> None:
    """C7 helper function."""
    frame = pd.DataFrame([_row()])
    first = add_c7_features(frame)
    second = add_c7_features(frame)

    pd.testing.assert_frame_equal(first, second)
    assert first.loc[0, "month_to_month_electronic"] == 1
    assert first.loc[0, "fiber_electronic"] == 1
    assert first.loc[0, "senior_month_to_month"] == 1
    assert first.loc[0, "high_monthly_new"] == 1
    assert np.isfinite(first[list(C7_NUMERIC)].to_numpy(dtype=float)).all()


def test_c7_feature_columns_are_unique_and_exclude_identity() -> None:
    """C7 helper function."""
    numeric, categorical = feature_columns_c7(ALL_C7_GROUPS)

    assert len(numeric) == len(set(numeric))
    assert len(categorical) == len(set(categorical))
    assert not (set(numeric) & set(categorical))
    assert "monthly_per_service" in numeric
    assert "customerID" not in numeric + categorical
    assert "Churn" not in numeric + categorical


def test_preprocessor_fit_transform_parity() -> None:
    """C7 helper function."""
    frame = pd.DataFrame([_row(), _row(tenure="0", TotalCharges=" ")])
    preprocessor = C7Preprocessor(groups=ALL_C7_GROUPS)

    fitted = preprocessor.fit(frame)
    first = fitted.transform(frame)
    second = fitted.transform(frame)

    np.testing.assert_allclose(first, second)
    assert first.shape[0] == 2
    assert np.isfinite(first).all()
    assert len(preprocessor.get_feature_names_out()) == first.shape[1]


def test_unknown_group_raises() -> None:
    """C7 helper function."""
    try:
        feature_columns_c7(("missing",))
    except ValueError as exc:
        assert "Unknown feature groups" in str(exc)
    else:
        raise AssertionError("unknown group should raise")
