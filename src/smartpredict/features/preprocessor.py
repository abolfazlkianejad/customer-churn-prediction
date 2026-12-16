"""Reusable scikit-learn preprocessing built from declarative configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from smartpredict.config.schema import DatasetSpec, FeatureConfig
from smartpredict.core.exceptions import FeatureEngineeringError

_SUPPORTED_IMPUTERS = {"median", "most_frequent"}

ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = (
    "avg_monthly_charge",
    "active_services_count",
    "is_month_to_month",
    "is_electronic_check",
    "has_internet_service",
)

SERVICE_FEATURE_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

INTERNET_ACTIVE_CATEGORIES: frozenset[str] = frozenset({"dsl", "fiber optic"})

_ENGINEERED_SOURCE_COLUMNS: tuple[str, ...] = (
    "tenure",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
    *SERVICE_FEATURE_COLUMNS,
)


@dataclass(frozen=True)
class FeatureSet:
    """Transformed arrays for all three splits plus the fitted feature names."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    feature_names: tuple[str, ...]


def _normalize_text_cell(value: Any) -> str:
    """Normalize one raw cell to a stripped lowercase string, or empty on NA."""
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower()


def _normalized_text_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return a lowercase stripped Series for ``column`` without failing if absent."""
    if column not in frame.columns:
        return pd.Series("", index=frame.index, dtype=object)
    return frame[column].map(_normalize_text_cell)


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a column to float64 safely, returning NaNs if missing."""
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    values = frame[column].astype(object).where(frame[column].notna(), np.nan)
    return pd.to_numeric(values, errors="coerce").astype("float64")


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Append deterministic, target-independent engineered features to a frame.

    All five engineered columns rely strictly on raw row inputs and never compute
    split-wide statistics, so training and inference stay identical without data
    leakage. Missing values in ``avg_monthly_charge`` (for positive-tenure rows
    lacking ``TotalCharges``, or missing ``tenure``) remain ``NaN`` so the
    training-fitted imputer handles them consistently.

    Args:
        frame: Input customer dataframe containing raw Telco schema columns.

    Returns:
        Copy of ``frame`` with engineered numeric features appended.

    """
    out = frame.copy()

    tenure = _numeric_series(out, "tenure")
    total_charges = _numeric_series(out, "TotalCharges")

    tenure_arr = tenure.to_numpy(dtype="float64", copy=False)
    total_arr = total_charges.to_numpy(dtype="float64", copy=False)

    avg_monthly = np.full(len(out), np.nan, dtype="float64")
    zero_tenure = np.isfinite(tenure_arr) & (tenure_arr == 0.0)
    valid_ratio = (
        np.isfinite(tenure_arr)
        & (tenure_arr > 0.0)
        & np.isfinite(total_arr)
    )
    avg_monthly[zero_tenure] = 0.0
    avg_monthly[valid_ratio] = total_arr[valid_ratio] / tenure_arr[valid_ratio]
    out["avg_monthly_charge"] = avg_monthly

    internet_norm = _normalized_text_series(out, "InternetService")
    has_internet = internet_norm.isin(INTERNET_ACTIVE_CATEGORIES).astype("float64")

    active_services = has_internet.copy()
    for service_col in SERVICE_FEATURE_COLUMNS:
        active_services = active_services + (
            _normalized_text_series(out, service_col) == "yes"
        ).astype("float64")
    out["active_services_count"] = active_services.astype("float64")

    contract_norm = _normalized_text_series(out, "Contract")
    out["is_month_to_month"] = (contract_norm == "month-to-month").astype("float64")

    payment_norm = _normalized_text_series(out, "PaymentMethod")
    out["is_electronic_check"] = (payment_norm == "electronic check").astype(
        "float64"
    )

    out["has_internet_service"] = has_internet.astype("float64")
    return out


class TelcoNumericFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer emitting numeric and engineered columns in order."""

    def __init__(
        self,
        numeric_columns: tuple[str, ...] = (),
        engineered_columns: tuple[str, ...] = ENGINEERED_NUMERIC_FEATURES,
        enabled: bool = True,
    ) -> None:
        """Initialize column names and feature-engineering toggle."""
        self.numeric_columns = numeric_columns
        self.engineered_columns = engineered_columns
        self.enabled = enabled

    def fit(
        self, X: pd.DataFrame, y: Any = None
    ) -> TelcoNumericFeatureEngineer:
        """Record input schema metadata without learning dataset statistics."""
        frame = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self.n_features_in_ = int(frame.shape[1])
        self.feature_names_in_ = np.asarray(
            [str(col) for col in frame.columns], dtype=object
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered features and return numeric columns in fixed order."""
        frame = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        work = add_engineered_features(frame) if self.enabled else frame.copy()
        ordered_columns = list(self.get_feature_names_out())
        selected: dict[str, pd.Series] = {}
        for column in ordered_columns:
            selected[column] = _numeric_series(work, column)
        return pd.DataFrame(selected, index=work.index)

    def get_feature_names_out(
        self, input_features: Any = None
    ) -> np.ndarray:
        """Return output numeric + engineered column names in deterministic order."""
        names = list(self.numeric_columns)
        if self.enabled:
            for column in self.engineered_columns:
                if column not in names:
                    names.append(column)
        return np.asarray(names, dtype=object)


def build_preprocessor(
    spec: DatasetSpec, config: FeatureConfig
) -> ColumnTransformer:
    """Create an unfitted preprocessing pipeline.

    Args:
        spec: Dataset specification declaring numeric and categorical columns.
        config: Preprocessing choices loaded from ``train.yaml``.

    Returns:
        Unfitted column transformer, ready to be fitted on training rows only.

    Raises:
        FeatureEngineeringError: If the configuration requests an unsupported
            imputation or encoding strategy.

    """
    if config.numeric_imputation.value not in _SUPPORTED_IMPUTERS:
        msg = f"Unsupported numeric imputation: {config.numeric_imputation!r}"
        raise FeatureEngineeringError(msg)
    if config.categorical_imputation.value not in _SUPPORTED_IMPUTERS:
        msg = f"Unsupported categorical imputation: {config.categorical_imputation!r}"
        raise FeatureEngineeringError(msg)

    numeric_steps: list[tuple[str, object]] = []
    if config.engineered_features:
        numeric_steps.append(
            (
                "engineer",
                TelcoNumericFeatureEngineer(
                    numeric_columns=tuple(spec.numeric_columns),
                    engineered_columns=ENGINEERED_NUMERIC_FEATURES,
                    enabled=True,
                ),
            )
        )
        numeric_input_columns = list(
            dict.fromkeys(
                [
                    *spec.numeric_columns,
                    *(
                        column
                        for column in _ENGINEERED_SOURCE_COLUMNS
                        if column in spec.expected_columns
                    ),
                ]
            )
        )
    else:
        numeric_input_columns = list(spec.numeric_columns)

    numeric_steps.append(
        ("imputer", SimpleImputer(strategy=config.numeric_imputation.value))
    )
    if config.scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    if config.categorical_encoding.value == "one_hot":
        encoder: object = OneHotEncoder(
            handle_unknown=config.handle_unknown, sparse_output=False
        )
    elif config.categorical_encoding.value == "ordinal":
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
    else:
        msg = f"Unsupported categorical encoding: {config.categorical_encoding!r}"
        raise FeatureEngineeringError(msg)

    categorical_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy=config.categorical_imputation.value)),
        ("encoder", encoder),
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric_input_columns),
            (
                "categorical",
                Pipeline(categorical_steps),
                list(spec.categorical_columns),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_features_frame(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    *,
    include_engineered: bool = True,
) -> pd.DataFrame:
    """Convert declared columns into sklearn-compatible dtypes and engineered cols.

    Args:
        frame: Coerced dataframe from the validation layer.
        spec: Dataset specification declaring column roles.
        include_engineered: Whether to append deterministic engineered numeric
            columns alongside raw features. Saved 45-feature bundles ignore
            extra columns via ``ColumnTransformer(remainder='drop')``.

    Returns:
        Copy with numeric columns as float64 and categorical columns as object.

    Raises:
        FeatureEngineeringError: If a declared numeric or categorical column is
            absent from the frame.

    """
    prepared = frame.copy()
    for column in spec.numeric_columns:
        if column not in prepared.columns:
            msg = f"Declared numeric column '{column}' is missing from the frame."
            raise FeatureEngineeringError(msg)
        prepared[column] = _numeric_series(prepared, column)
    for column in spec.categorical_columns:
        if column not in prepared.columns:
            msg = (
                f"Declared categorical column '{column}' is missing from the frame."
            )
            raise FeatureEngineeringError(msg)
        values = prepared[column].astype(object)
        prepared[column] = values.where(values.notna(), np.nan)
    if include_engineered:
        prepared = add_engineered_features(prepared)
    return prepared


def fit_transform_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    spec: DatasetSpec,
    config: FeatureConfig,
) -> tuple[FeatureSet, ColumnTransformer]:
    """Fit preprocessing on training rows only and transform all three splits.

    Args:
        train: Training dataframe from the splitter.
        validation: Validation dataframe from the splitter.
        test: Test dataframe from the splitter.
        spec: Dataset specification declaring column roles.
        config: Preprocessing choices.

    Returns:
        Transformed feature sets and the fitted preprocessor for reuse.

    Raises:
        FeatureEngineeringError: If fitting or transformation fails, or if the
            transformed matrices contain missing values.

    """
    preprocessor = build_preprocessor(spec, config)
    train_prepared = prepare_features_frame(
        train, spec, include_engineered=config.engineered_features
    )
    validation_prepared = prepare_features_frame(
        validation, spec, include_engineered=config.engineered_features
    )
    test_prepared = prepare_features_frame(
        test, spec, include_engineered=config.engineered_features
    )

    try:
        train_array = preprocessor.fit_transform(train_prepared)
        validation_array = preprocessor.transform(validation_prepared)
        test_array = preprocessor.transform(test_prepared)
    except (ValueError, TypeError, KeyError) as exc:
        msg = f"Feature preprocessing failed: {exc}"
        raise FeatureEngineeringError(msg) from exc

    arrays = (train_array, validation_array, test_array)
    if any(np.isnan(array).any() for array in arrays):
        msg = "Preprocessing produced missing values in the transformed features."
        raise FeatureEngineeringError(msg)

    return (
        FeatureSet(
            train=train_array,
            validation=validation_array,
            test=test_array,
            feature_names=tuple(
                str(name) for name in preprocessor.get_feature_names_out()
            ),
        ),
        preprocessor,
    )
