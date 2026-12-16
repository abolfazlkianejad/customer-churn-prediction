"""Tests for the reusable sklearn preprocessing pipeline."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from smartpredict.config.loader import load_training_config
from smartpredict.config.schema import (
    DatasetSpec,
    FeatureConfig,
    ImputationStrategy,
)
from smartpredict.core.exceptions import FeatureEngineeringError
from smartpredict.data.schema import DatasetSchema
from smartpredict.data.splitter import SplitResult, stratified_split
from smartpredict.data.validation import validate_dataset
from smartpredict.features.preprocessor import (
    ENGINEERED_NUMERIC_FEATURES,
    SERVICE_FEATURE_COLUMNS,
    add_engineered_features,
    build_preprocessor,
    fit_transform_features,
    prepare_features_frame,
)


@dataclass(frozen=True)
class PreparedData:
    """Validated and split data plus the configured feature settings."""

    split: SplitResult
    spec: DatasetSpec
    config: FeatureConfig


@pytest.fixture()
def prepared_data(
    synthetic_frame: pd.DataFrame,
    dataset_schema: DatasetSchema,
    dataset_spec: DatasetSpec,
) -> PreparedData:
    """Validate and split the synthetic dataset for preprocessing tests."""
    coerced, report = validate_dataset(synthetic_frame, dataset_schema)
    report.raise_if_invalid()
    return PreparedData(
        split=stratified_split(coerced, dataset_spec),
        spec=dataset_spec,
        config=load_training_config().features,
    )


def test_build_preprocessor_is_unfitted(prepared_data: PreparedData) -> None:
    """The builder returns a reusable, unfitted transformer."""
    preprocessor = build_preprocessor(prepared_data.spec, prepared_data.config)
    assert {name for name, _, _ in preprocessor.transformers} == {
        "numeric",
        "categorical",
    }
    assert not hasattr(preprocessor, "transformers_")


def test_fit_transform_returns_aligned_arrays(prepared_data: PreparedData) -> None:
    """Fitted features align with their input splits and contain no NaNs."""
    features, _ = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    assert features.train.shape[0] == prepared_data.split.train.shape[0]
    assert features.validation.shape[0] == prepared_data.split.validation.shape[0]
    assert features.test.shape[0] == prepared_data.split.test.shape[0]
    assert features.train.shape[1] == len(features.feature_names)
    for engineered in ENGINEERED_NUMERIC_FEATURES:
        assert engineered in features.feature_names
    assert not np.isnan(features.train).any()
    assert not np.isnan(features.validation).any()
    assert not np.isnan(features.test).any()


def test_one_hot_encoder_creates_named_columns(prepared_data: PreparedData) -> None:
    """Categorical values become one-hot columns."""
    features, _ = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    assert any(name.startswith("gender_") for name in features.feature_names)
    assert "tenure" in features.feature_names


def test_imputation_statistics_come_from_training_only(
    prepared_data: PreparedData,
) -> None:
    """Validation values cannot influence fitted imputation statistics."""
    _, preprocessor = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    imputer = numeric_pipeline.named_steps["imputer"]
    tenure_index = prepared_data.spec.numeric_columns.index("tenure")
    train_median = prepared_data.split.train["tenure"].median()
    assert imputer.statistics_[tenure_index] == pytest.approx(train_median)

    altered_validation = prepared_data.split.validation.copy()
    altered_validation["tenure"] = 1000
    assert np.median(altered_validation["tenure"]) != pytest.approx(train_median)


def test_unknown_categories_are_handled(prepared_data: PreparedData) -> None:
    """Unseen categories do not break validation-time transformation."""
    altered_validation = prepared_data.split.validation.copy()
    altered_validation["InternetService"] = "Satellite"
    features, _ = fit_transform_features(
        prepared_data.split.train,
        altered_validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    assert features.validation.shape[1] == features.train.shape[1]
    assert not np.isnan(features.validation).any()


def test_scaling_can_be_disabled(prepared_data: PreparedData) -> None:
    """The scaler step follows configuration."""
    config = FeatureConfig(scale_numeric=False)
    preprocessor = build_preprocessor(prepared_data.spec, config)
    numeric_pipeline = next(
        transformer
        for name, transformer, _ in preprocessor.transformers
        if name == "numeric"
    )
    assert "scaler" not in numeric_pipeline.named_steps

    features, _ = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        config,
    )
    assert not np.isnan(features.train).any()


def test_fitted_preprocessor_can_be_serialized(prepared_data: PreparedData) -> None:
    """A fitted preprocessor can be pickled for inference reuse."""
    features, preprocessor = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    restored = pickle.loads(pickle.dumps(preprocessor))
    transformed = restored.transform(prepared_data.split.test)
    np.testing.assert_allclose(transformed, features.test)


def test_unsupported_imputation_raises(prepared_data: PreparedData) -> None:
    """Unsupported strategies fail explicitly."""
    config = FeatureConfig(numeric_imputation=ImputationStrategy.DROP)
    with pytest.raises(FeatureEngineeringError, match="Unsupported numeric"):
        build_preprocessor(prepared_data.spec, config)


def test_prepare_features_frame_rejects_missing_declared_column(
    prepared_data: PreparedData,
) -> None:
    """Missing declared model inputs must fail loudly, not be skipped."""
    frame = prepared_data.split.train.drop(columns=["tenure"])

    with pytest.raises(FeatureEngineeringError, match="tenure"):
        prepare_features_frame(frame, prepared_data.spec)


def test_prepare_features_frame_rejects_missing_categorical_column(
    prepared_data: PreparedData,
) -> None:
    """Categorical schema columns are also required at preparation time."""
    frame = prepared_data.split.train.drop(columns=["Contract"])

    with pytest.raises(FeatureEngineeringError, match="Contract"):
        prepare_features_frame(frame, prepared_data.spec)


def test_prepare_features_frame_allows_extra_columns_and_valid_input(
    prepared_data: PreparedData,
) -> None:
    """Extra columns do not break preparation of valid declared inputs."""
    frame = prepared_data.split.train.copy()
    frame["unexpected_extra"] = "ignored"

    prepared = prepare_features_frame(frame, prepared_data.spec)

    assert "unexpected_extra" in prepared.columns
    assert prepared["tenure"].dtype == np.float64
    assert prepared["Contract"].dtype == object
    for engineered in ENGINEERED_NUMERIC_FEATURES:
        assert engineered in prepared.columns


def test_engineered_features_exact_values_and_zero_tenure() -> None:
    """All five engineered features compute correctly, including tenure == 0."""
    frame = pd.DataFrame(
        [
            {
                "tenure": 10,
                "TotalCharges": 550.0,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaymentMethod": "Electronic check",
            },
            {
                "tenure": 0,
                "TotalCharges": "",
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year",
                "PaymentMethod": "Bank transfer (automatic)",
            },
        ]
    )

    result = add_engineered_features(frame)

    # Row 0: 550 / 10 = 55.0; Fiber optic (1) + Phone + Multiple + Sec + Support = 5
    assert result.loc[0, "avg_monthly_charge"] == pytest.approx(55.0)
    assert result.loc[0, "active_services_count"] == pytest.approx(5.0)
    assert result.loc[0, "is_month_to_month"] == pytest.approx(1.0)
    assert result.loc[0, "is_electronic_check"] == pytest.approx(1.0)
    assert result.loc[0, "has_internet_service"] == pytest.approx(1.0)

    # Row 1: zero tenure produces finite 0.0 (no division-by-zero) and 0 services
    assert np.isfinite(result.loc[1, "avg_monthly_charge"])
    assert result.loc[1, "avg_monthly_charge"] == pytest.approx(0.0)
    assert result.loc[1, "active_services_count"] == pytest.approx(0.0)
    assert result.loc[1, "is_month_to_month"] == pytest.approx(0.0)
    assert result.loc[1, "is_electronic_check"] == pytest.approx(0.0)
    assert result.loc[1, "has_internet_service"] == pytest.approx(0.0)


def test_engineered_features_handle_missing_and_unexpected_categories(
    prepared_data: PreparedData,
) -> None:
    """Missing values use training median imputation and unseen categories stay safe."""
    raw = pd.DataFrame(
        [
            {
                "tenure": 12,
                "TotalCharges": None,
                "PhoneService": None,
                "MultipleLines": "UnexpectedLine",
                "InternetService": "Satellite",
                "OnlineSecurity": np.nan,
                "OnlineBackup": "?",
                "DeviceProtection": "No internet service",
                "TechSupport": "yes ",
                "StreamingTV": None,
                "StreamingMovies": "NO",
                "Contract": "  UnknownContract  ",
                "PaymentMethod": None,
            }
        ]
    )

    engineered = add_engineered_features(raw)

    assert np.isnan(engineered.loc[0, "avg_monthly_charge"])
    assert engineered.loc[0, "active_services_count"] == pytest.approx(1.0)
    assert engineered.loc[0, "is_month_to_month"] == pytest.approx(0.0)
    assert engineered.loc[0, "is_electronic_check"] == pytest.approx(0.0)
    assert engineered.loc[0, "has_internet_service"] == pytest.approx(0.0)

    validation = prepared_data.split.validation.copy()
    validation.loc[validation.index[0], "TotalCharges"] = np.nan
    validation.loc[validation.index[0], "tenure"] = 10
    validation.loc[validation.index[0], "InternetService"] = "Satellite"
    validation.loc[validation.index[0], "Contract"] = "Unknown"
    features, preprocessor = fit_transform_features(
        prepared_data.split.train,
        validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    assert not np.isnan(features.validation).any()
    assert features.validation.shape[1] == len(preprocessor.get_feature_names_out())


def test_training_and_inference_preprocessing_are_identical(
    prepared_data: PreparedData,
) -> None:
    """Batch training output matches prepared inference transformation exactly."""
    features, preprocessor = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    prepared_test = prepare_features_frame(
        prepared_data.split.test,
        prepared_data.spec,
        include_engineered=True,
    )
    via_prepared = preprocessor.transform(prepared_test)
    via_raw = preprocessor.transform(prepared_data.split.test)

    np.testing.assert_allclose(via_prepared, features.test)
    np.testing.assert_allclose(via_raw, features.test)


def test_legacy_preprocessor_option_preserves_non_engineered_contract(
    prepared_data: PreparedData,
) -> None:
    """Disabling engineered_features reproduces the baseline 45-feature pipeline."""
    legacy_config = FeatureConfig(engineered_features=False)
    features, _ = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        legacy_config,
    )
    for engineered in ENGINEERED_NUMERIC_FEATURES:
        assert engineered not in features.feature_names
    assert len(features.feature_names) == 45


def test_numeric_branch_receives_all_required_categorical_sources(
    prepared_data: PreparedData,
) -> None:
    """ColumnTransformer exposes Contract, Payment, Internet, and services."""
    preprocessor = build_preprocessor(prepared_data.spec, prepared_data.config)
    numeric_columns = next(
        columns
        for name, _, columns in preprocessor.transformers
        if name == "numeric"
    )
    required_sources = {
        "tenure",
        "TotalCharges",
        "Contract",
        "PaymentMethod",
        "InternetService",
        *SERVICE_FEATURE_COLUMNS,
    }
    assert required_sources <= set(numeric_columns)

    no_scale_config = FeatureConfig(scale_numeric=False, engineered_features=True)
    features, fitted = fit_transform_features(
        prepared_data.split.train,
        prepared_data.split.validation,
        prepared_data.split.test,
        prepared_data.spec,
        no_scale_config,
    )
    assert len(features.feature_names) == 50

    base_row = prepared_data.split.test.iloc[[0]].copy()
    base_row["tenure"] = 10
    base_row["TotalCharges"] = 500.0
    base_row["Contract"] = "Two year"
    base_row["PaymentMethod"] = "Mailed check"
    base_row["InternetService"] = "No"
    for col in SERVICE_FEATURE_COLUMNS:
        base_row[col] = (
            "No phone service"
            if col == "MultipleLines"
            else ("No" if col == "PhoneService" else "No internet service")
        )

    modified_row = base_row.copy()
    modified_row["Contract"] = "Month-to-month"
    modified_row["PaymentMethod"] = "Electronic check"
    modified_row["InternetService"] = "Fiber optic"
    modified_row["PhoneService"] = "Yes"
    modified_row["OnlineSecurity"] = "Yes"

    out_base = fitted.transform(base_row)
    out_mod = fitted.transform(modified_row)
    idx_map = {name: i for i, name in enumerate(features.feature_names)}

    assert out_base[0, idx_map["is_month_to_month"]] == pytest.approx(0.0)
    assert out_base[0, idx_map["is_electronic_check"]] == pytest.approx(0.0)
    assert out_base[0, idx_map["has_internet_service"]] == pytest.approx(0.0)
    assert out_base[0, idx_map["active_services_count"]] == pytest.approx(0.0)

    assert out_mod[0, idx_map["is_month_to_month"]] == pytest.approx(1.0)
    assert out_mod[0, idx_map["is_electronic_check"]] == pytest.approx(1.0)
    assert out_mod[0, idx_map["has_internet_service"]] == pytest.approx(1.0)
    assert out_mod[0, idx_map["active_services_count"]] == pytest.approx(3.0)


def test_avg_monthly_charge_imputer_uses_training_median_only(
    prepared_data: PreparedData,
) -> None:
    """Engineered avg_monthly_charge imputation fits strictly on training rows."""
    validation = prepared_data.split.validation.copy()
    validation["tenure"] = 1
    validation["TotalCharges"] = 9999.0

    _, preprocessor = fit_transform_features(
        prepared_data.split.train,
        validation,
        prepared_data.split.test,
        prepared_data.spec,
        prepared_data.config,
    )
    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    imputer = numeric_pipeline.named_steps["imputer"]
    engineered_names = list(
        numeric_pipeline.named_steps["engineer"].get_feature_names_out()
    )
    avg_idx = engineered_names.index("avg_monthly_charge")
    train_engineered = add_engineered_features(prepared_data.split.train)
    expected_train_median = train_engineered["avg_monthly_charge"].median()
    assert imputer.statistics_[avg_idx] == pytest.approx(expected_train_median)
