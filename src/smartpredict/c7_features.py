"""C7 additional engineered features and deployment-compatible preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from smartpredict.c6_features import (
    FEATURE_GROUPS as C6_GROUPS,
)
from smartpredict.c6_features import (
    NUMERIC_BASE,
)
from smartpredict.c6_features import (
    add_engineered_features as add_c6_features,
)
from smartpredict.c6_features import (
    feature_columns as c6_feature_columns,
)

C7_NUMERIC: tuple[str, ...] = (
    "month_to_month_electronic",
    "tenure_per_contract_year",
    "monthly_per_service",
    "service_per_tenure",
    "no_security_support",
    "fiber_electronic",
    "senior_month_to_month",
    "high_monthly_new",
)

C7_GROUPS: dict[str, tuple[str, ...]] = {
    **C6_GROUPS,
    "c7_interactions": C7_NUMERIC,
}

ALL_C7_GROUPS = tuple(C7_GROUPS)


def _as_text(value: Any) -> str:
    """C7 helper function."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().lower()


def add_c7_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Append C7 interactions to the C6 engineered frame; target-independent."""
    out = add_c6_features(frame)
    contract = out["Contract"].map(_as_text)
    payment = out["PaymentMethod"].map(_as_text)
    internet = out["InternetService"].map(_as_text)
    tenure = pd.to_numeric(out["tenure"], errors="coerce").fillna(0.0)
    monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0)
    n_services = out["n_services"].astype(float)
    contract_rank = out["contract_rank"].astype(float)
    electronic = payment.eq("electronic check")
    month_to_month = contract.eq("month-to-month")
    senior = pd.to_numeric(out["SeniorCitizen"], errors="coerce").fillna(0.0).eq(1.0)
    no_security = out["OnlineSecurity"].map(_as_text).eq("no")
    no_support = out["TechSupport"].map(_as_text).eq("no")

    out["month_to_month_electronic"] = (month_to_month & electronic).astype(int)
    out["tenure_per_contract_year"] = tenure / (contract_rank + 1.0)
    out["monthly_per_service"] = monthly / np.maximum(n_services, 1.0)
    out["service_per_tenure"] = n_services / np.maximum(tenure, 1.0)
    out["no_security_support"] = (no_security & no_support).astype(int)
    out["fiber_electronic"] = (internet.eq("fiber optic") & electronic).astype(int)
    out["senior_month_to_month"] = (senior & month_to_month).astype(int)
    out["high_monthly_new"] = ((monthly >= 80.0) & (tenure <= 12)).astype(int)
    return out


def feature_columns_c7(
    groups: tuple[str, ...] | list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return numeric and categorical columns for the requested C7 groups."""
    requested = set(groups or ())
    unknown = requested - set(C7_GROUPS)
    if unknown:
        msg = f"Unknown feature groups: {sorted(unknown)}"
        raise ValueError(msg)
    numeric, categorical = c6_feature_columns(
        tuple(g for g in requested if g in C6_GROUPS)
    )
    for group in C7_GROUPS:
        if group not in requested or group in C6_GROUPS:
            continue
        for column in C7_GROUPS[group]:
            if column in C7_NUMERIC or column in NUMERIC_BASE:
                numeric.append(column)
            else:
                categorical.append(column)
    return numeric, categorical


class C7Preprocessor(BaseEstimator, TransformerMixin):
    """Fold-local numeric coercion, imputation, scaling and one-hot encoding."""

    def __init__(
        self,
        groups: tuple[str, ...] | list[str] | None = None,
        *,
        scale_numeric: bool = True,
        collapse_no_internet: bool = False,
    ) -> None:
        """C7 helper function."""
        self.groups = tuple(groups or ())
        self.scale_numeric = scale_numeric
        self.collapse_no_internet = collapse_no_internet
        self.transformer_ = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """C7 helper function."""
        prepared = add_c7_features(X)
        if self.collapse_no_internet:
            for column in (
                "MultipleLines",
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
            ):
                prepared[column] = prepared[column].replace(
                    {"No internet service": "No", "No phone service": "No"}
                )
        for column in NUMERIC_BASE:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        return prepared

    def fit(self, X: pd.DataFrame, y: Any = None) -> C7Preprocessor:
        """Fit imputation, scaling and encoding on the supplied rows only."""
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        prepared = self._prepare(X)
        numeric, categorical = feature_columns_c7(self.groups)
        numeric_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if self.scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        self.transformer_ = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(numeric_steps),
                    numeric,
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore", sparse_output=False
                                ),
                            ),
                        ]
                    ),
                    categorical,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.transformer_.fit(prepared, y)
        return self

    def transform(self, X: pd.DataFrame):
        """Apply feature engineering then the fitted column transformer."""
        return self.transformer_.transform(self._prepare(X))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return transformed feature names from the fitted transformer."""
        return self.transformer_.get_feature_names_out(input_features)
