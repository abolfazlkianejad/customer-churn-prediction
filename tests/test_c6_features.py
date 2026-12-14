"""Software tests for C6 engineered feature transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smartpredict.c6_features import (
    C6Preprocessor,
    ENGINEERED_CATEGORICAL,
    ENGINEERED_NUMERIC,
    FEATURE_GROUPS,
    FeatureEngineer,
    add_engineered_features,
    feature_columns,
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


def test_engineered_columns_are_added_without_mutating_input() -> None:
    frame = pd.DataFrame([_row()])
    original = frame.copy(deep=True)

    result = add_engineered_features(frame)

    pd.testing.assert_frame_equal(frame, original)
    for column in (*ENGINEERED_NUMERIC, *ENGINEERED_CATEGORICAL):
        assert column in result.columns


def test_blank_total_charges_for_new_customer_is_zero() -> None:
    frame = pd.DataFrame([_row(tenure="0", TotalCharges=" ")])

    result = add_engineered_features(frame)

    assert result.loc[0, "total_charges_filled"] == 0.0
    assert result.loc[0, "new_customer"] == 1
    assert result.loc[0, "tenure_group"] == "0-6"


def test_features_do_not_depend_on_target() -> None:
    frame = pd.DataFrame([_row(Churn="No"), _row(Churn="Yes")])

    result = add_engineered_features(frame)
    targets = result[[c for c in result.columns if c in ENGINEERED_NUMERIC]]

    frame_flipped = frame.copy()
    frame_flipped["Churn"] = frame_flipped["Churn"].map({"No": "Yes", "Yes": "No"})
    flipped = add_engineered_features(frame_flipped)
    flipped_targets = flipped[[c for c in flipped.columns if c in ENGINEERED_NUMERIC]]

    pd.testing.assert_frame_equal(targets, flipped_targets)


def test_service_and_contract_features_are_deterministic() -> None:
    result = add_engineered_features(pd.DataFrame([_row()]))

    assert result.loc[0, "n_services"] == 4
    assert result.loc[0, "security_support_count"] == 0
    assert result.loc[0, "streaming_count"] == 1
    assert result.loc[0, "fiber_no_support"] == 1
    assert result.loc[0, "contract_rank"] == 0.0
    assert result.loc[0, "paperless_electronic"] == 1


def test_feature_columns_are_unique_and_grouped() -> None:
    numeric, categorical = feature_columns(tuple(FEATURE_GROUPS))

    assert len(numeric) == len(set(numeric))
    assert len(categorical) == len(set(categorical))
    assert not (set(numeric) & set(categorical))
    assert "n_services" in numeric
    assert "tenure_group" in categorical
    assert "customerID" not in numeric + categorical
    assert "Churn" not in numeric + categorical


def test_unknown_feature_group_raises() -> None:
    try:
        feature_columns(("not_a_group",))
    except ValueError as exc:
        assert "Unknown feature groups" in str(exc)
    else:
        raise AssertionError("unknown group should raise ValueError")


def test_feature_engineer_is_stateless_and_reusable() -> None:
    engineer = FeatureEngineer(groups=("lifecycle", "service"))
    frame = pd.DataFrame([_row()])

    first = engineer.fit(frame).transform(frame)
    second = engineer.transform(frame)

    pd.testing.assert_frame_equal(first, second)
    assert "new_customer" in first.columns
    assert "n_services" in first.columns
    assert np.isfinite(first["n_services"]).all()


def test_preprocessor_collapse_is_applied_identically_in_fit_and_transform() -> None:
    frame = pd.DataFrame(
        [
            _row(InternetService="Fiber optic", OnlineSecurity="No internet service"),
            _row(InternetService="DSL", OnlineSecurity="Yes"),
        ]
    )
    preprocessor = C6Preprocessor(groups=(), collapse_no_internet=True)

    preprocessor.fit(frame)
    fitted = preprocessor.transformer_.named_transformers_["categorical"]
    encoder = fitted.named_steps["encoder"]
    assert all(
        "No internet service" not in list(categories)
        for categories in encoder.categories_
    )

    transformed = preprocessor.transform(frame)
    assert transformed.shape[0] == 2
    assert np.isfinite(transformed).all()
