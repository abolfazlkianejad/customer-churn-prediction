"""C6 engineered features for churn prediction.

All transformations are row-wise and target-independent. No fitted statistics
are learned here; imputation, scaling and encoding stay inside the sklearn
pipeline so that every fold is fitted on training rows only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC_BASE: tuple[str, ...] = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

CATEGORICAL_BASE: tuple[str, ...] = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

ENGINEERED_NUMERIC: tuple[str, ...] = (
    "new_customer",
    "long_tenure",
    "tenure_years",
    "total_charges_filled",
    "avg_charge_per_tenure",
    "charge_residual",
    "contract_rank",
    "contract_tenure",
    "n_services",
    "security_support_count",
    "streaming_count",
    "fiber_no_support",
    "internet_no_security",
    "household_count",
    "paperless_electronic",
    "senior_household",
)

ENGINEERED_CATEGORICAL: tuple[str, ...] = ("tenure_group",)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "lifecycle": ("new_customer", "long_tenure", "tenure_years", "tenure_group"),
    "financial": (
        "total_charges_filled",
        "avg_charge_per_tenure",
        "charge_residual",
    ),
    "contract": ("contract_rank", "contract_tenure", "paperless_electronic"),
    "service": (
        "n_services",
        "security_support_count",
        "streaming_count",
        "fiber_no_support",
        "internet_no_security",
    ),
    "profile": ("household_count", "senior_household"),
}

_BINARY_SERVICE_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

_CONTRACT_RANK = {
    "month-to-month": 0.0,
    "one year": 1.0,
    "two year": 2.0,
}


def _as_text(value: Any) -> str:
    """Normalize a raw cell to a lowercase stripped string."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().lower()


def _as_number(value: Any) -> float:
    """Coerce a raw cell to float, returning NaN when impossible."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with target-independent engineered features appended.

    The raw API input schema is unchanged. All new columns are computed from
    existing raw fields only; no target, label, or fitted statistic is used.
    """
    out = frame.copy()

    tenure = out["tenure"].map(_as_number)
    monthly = out["MonthlyCharges"].map(_as_number)
    total_raw = out["TotalCharges"].map(_as_number)

    # The 11 supplied blanks all have tenure == 0; zero is the mathematically
    # consistent charge for a customer with no tenure. Other NaNs are retained
    # for the in-pipeline median imputer.
    total = total_raw.where(~((total_raw.isna()) & (tenure.fillna(-1) == 0)), 0.0)
    safe_tenure = tenure.fillna(0.0).clip(lower=0.0)
    safe_monthly = monthly.fillna(0.0)

    out["new_customer"] = (safe_tenure <= 6).astype(int)
    out["long_tenure"] = (safe_tenure >= 48).astype(int)
    out["tenure_years"] = safe_tenure / 12.0
    out["tenure_group"] = pd.cut(
        safe_tenure,
        bins=[-0.001, 6, 12, 24, 48, 72],
        labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
    ).astype(str)
    out.loc[safe_tenure > 72, "tenure_group"] = "73+"

    out["total_charges_filled"] = total
    out["avg_charge_per_tenure"] = total / np.maximum(safe_tenure, 1.0)
    out["charge_residual"] = total - safe_monthly * safe_tenure

    contract = out["Contract"].map(_as_text)
    contract_rank = contract.map(_CONTRACT_RANK).fillna(0.0).astype(float)
    out["contract_rank"] = contract_rank
    out["contract_tenure"] = contract_rank * safe_tenure

    yes = {column: out[column].map(_as_text) == "yes" for column in _BINARY_SERVICE_COLUMNS}
    internet = out["InternetService"].map(_as_text)
    has_internet = internet.ne("no") & internet.ne("")
    service_flags = [has_internet.astype(int)]
    service_flags.extend(yes[column].astype(int) for column in _BINARY_SERVICE_COLUMNS)
    out["n_services"] = sum(service_flags)

    out["security_support_count"] = (
        yes["OnlineSecurity"].astype(int) + yes["TechSupport"].astype(int)
    )
    out["streaming_count"] = (
        yes["StreamingTV"].astype(int) + yes["StreamingMovies"].astype(int)
    )
    out["fiber_no_support"] = (
        (internet == "fiber optic") & ~yes["TechSupport"]
    ).astype(int)
    out["internet_no_security"] = (
        has_internet & ~yes["OnlineSecurity"]
    ).astype(int)

    partner = out["Partner"].map(_as_text) == "yes"
    dependents = out["Dependents"].map(_as_text) == "yes"
    senior = out["SeniorCitizen"].map(_as_number).fillna(0.0) == 1.0
    out["household_count"] = (partner.astype(int) + dependents.astype(int))
    out["paperless_electronic"] = (
        (out["PaperlessBilling"].map(_as_text) == "yes")
        & (out["PaymentMethod"].map(_as_text) == "electronic check")
    ).astype(int)
    out["senior_household"] = (
        senior & (partner | dependents)
    ).astype(int)

    return out


def feature_columns(groups: tuple[str, ...] | list[str] | None = None) -> tuple[list[str], list[str]]:
    """Return numeric and categorical columns for the requested feature groups."""
    requested = set(groups or ())
    unknown = requested - set(FEATURE_GROUPS)
    if unknown:
        msg = f"Unknown feature groups: {sorted(unknown)}"
        raise ValueError(msg)

    numeric = list(NUMERIC_BASE)
    categorical = list(CATEGORICAL_BASE)
    for group in FEATURE_GROUPS:
        if group not in requested:
            continue
        for column in FEATURE_GROUPS[group]:
            if column in ENGINEERED_NUMERIC:
                numeric.append(column)
            else:
                categorical.append(column)
    return numeric, categorical


class C6Preprocessor(BaseEstimator, TransformerMixin):
    """Deployment-compatible preprocessor with row-wise feature engineering."""

    def __init__(
        self,
        groups: tuple[str, ...] | list[str] | None = None,
        *,
        scale_numeric: bool = True,
        collapse_no_internet: bool = False,
    ) -> None:
        self.groups = tuple(groups or ())
        self.scale_numeric = scale_numeric
        self.collapse_no_internet = collapse_no_internet
        self.engineer_ = FeatureEngineer(self.groups)
        self.transformer_ = None

    def _collapse_categories(self, engineered: pd.DataFrame) -> pd.DataFrame:
        """Apply the same category collapse in fit and transform."""
        if not self.collapse_no_internet:
            return engineered
        collapsed = engineered.copy()
        for column in (
            "MultipleLines",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ):
            collapsed[column] = collapsed[column].replace(
                {"No internet service": "No", "No phone service": "No"}
            )
        return collapsed

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Coerce raw numeric strings and apply the configured category collapse."""
        prepared = self._collapse_categories(self.engineer_.transform(X))
        for column in NUMERIC_BASE:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        return prepared

    def fit(self, X: pd.DataFrame, y: Any = None) -> C6Preprocessor:
        """Fit imputation, scaling and encoding on the supplied rows only."""
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        engineered = self._prepare(X)
        numeric, categorical = feature_columns(self.groups)
        numeric_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if self.scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        categorical_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
        self.transformer_ = ColumnTransformer(
            transformers=[
                ("numeric", Pipeline(numeric_steps), numeric),
                ("categorical", Pipeline(categorical_steps), categorical),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.transformer_.fit(engineered, y)
        return self

    def transform(self, X: pd.DataFrame):
        """Apply feature engineering then the fitted column transformer."""
        return self.transformer_.transform(self._prepare(X))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return transformed feature names from the fitted inner transformer."""
        return self.transformer_.get_feature_names_out(input_features)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Sklearn transformer that appends C6 engineered columns."""

    def __init__(self, groups: tuple[str, ...] | list[str] | None = None) -> None:
        self.groups = tuple(groups or ())

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureEngineer:
        """Stateless fit; all transformations are row-wise."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Append engineered features without mutating the caller's frame."""
        return add_engineered_features(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output column names in deterministic order."""
        numeric, categorical = feature_columns(self.groups)
        return np.asarray([*numeric, *categorical], dtype=object)
