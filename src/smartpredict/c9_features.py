"""C9 targeted feature hypotheses built on the C6/C7 representations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from smartpredict.c6_features import NUMERIC_BASE
from smartpredict.c7_features import ALL_C7_GROUPS, add_c7_features
from smartpredict.c7_features import feature_columns_c7 as c7_feature_columns

try:
    from catboost import CatBoostClassifier as _CatBoostClassifier
except ImportError:  # pragma: no cover - CatBoost is optional
    _CatBoostClassifier = None


if _CatBoostClassifier is not None:

    class C9CatBoostClassifier(_CatBoostClassifier):
        """CatBoost variant that keeps its feature count after joblib reload."""

        @property
        def n_features_in_(self) -> int:
            """Return the persisted feature count from fit, even after reload."""
            count = getattr(self, "_c9_feature_count", 0)
            if count:
                return int(count)
            return int(super().n_features_in_)

        def fit(self, X, y=None, **kwargs):
            """Record the feature count alongside the standard CatBoost fit."""
            result = super().fit(X, y, **kwargs)
            matrix = np.asarray(X)
            self._c9_feature_count = int(matrix.shape[1] if matrix.ndim > 1 else 1)
            return result

        def __getstate__(self):
            """Include the persisted feature count in the serialized state."""
            state = dict(super().__getstate__())
            state["_c9_feature_count"] = getattr(self, "_c9_feature_count", 0)
            return state

        def __setstate__(self, state):
            """Restore the feature count before CatBoost rebuilds its model."""
            state = dict(state)
            count = state.pop("_c9_feature_count", 0)
            super().__setstate__(state)
            self._c9_feature_count = int(count)

else:  # pragma: no cover - CatBoost is optional
    C9CatBoostClassifier = None

C9_NUMERIC: tuple[str, ...] = (
    "tenure_log",
    "tenure_sq_scaled",
    "monthly_charges_log",
    "total_charges_log",
    "monthly_per_tenure",
    "m2m_fiber_no_security",
    "m2m_electronic_paperless",
    "fiber_no_support_no_security",
)

C9_GROUPS: dict[str, tuple[str, ...]] = {
    "tenure_nonlinear": ("tenure_log", "tenure_sq_scaled"),
    "charges_nonlinear": (
        "monthly_charges_log",
        "total_charges_log",
        "monthly_per_tenure",
    ),
    "contract_service": (
        "m2m_fiber_no_security",
        "m2m_electronic_paperless",
        "fiber_no_support_no_security",
    ),
}

ALL_C9_GROUPS = tuple(C9_GROUPS)


def _as_text(value: Any) -> str:
    """Normalize a raw categorical cell to lowercase text."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().lower()


def add_c9_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Append C9 target-independent hypotheses to the C7 engineered frame."""
    out = add_c7_features(frame)
    tenure = pd.to_numeric(out["tenure"], errors="coerce").fillna(0.0).clip(lower=0.0)
    monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0)
    total = pd.to_numeric(out["total_charges_filled"], errors="coerce")

    out["tenure_log"] = np.log1p(tenure)
    out["tenure_sq_scaled"] = (tenure**2) / 1000.0
    out["monthly_charges_log"] = np.log1p(monthly)
    out["total_charges_log"] = np.log1p(total.clip(lower=0.0))
    out["monthly_per_tenure"] = monthly / np.maximum(tenure, 1.0)

    contract = out["Contract"].map(_as_text)
    internet = out["InternetService"].map(_as_text)
    payment = out["PaymentMethod"].map(_as_text)
    paperless = out["PaperlessBilling"].map(_as_text).eq("yes")
    no_security = out["OnlineSecurity"].map(_as_text).eq("no")
    no_support = out["TechSupport"].map(_as_text).eq("no")
    month_to_month = contract.eq("month-to-month")
    fiber = internet.eq("fiber optic")

    out["m2m_fiber_no_security"] = (
        month_to_month & fiber & no_security
    ).astype(int)
    out["m2m_electronic_paperless"] = (
        month_to_month & payment.eq("electronic check") & paperless
    ).astype(int)
    out["fiber_no_support_no_security"] = (
        fiber & no_support & no_security
    ).astype(int)
    return out


def feature_columns_c9(
    groups: tuple[str, ...] | list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return numeric/categorical columns for C6+C7+C9 group selection."""
    requested = set(groups or ())
    unknown = requested - (set(C9_GROUPS) | set(ALL_C7_GROUPS))
    if unknown:
        msg = f"Unknown feature groups: {sorted(unknown)}"
        raise ValueError(msg)
    numeric, categorical = c7_feature_columns(
        tuple(group for group in requested if group in ALL_C7_GROUPS)
    )
    for group in C9_GROUPS:
        if group in requested:
            numeric.extend(C9_GROUPS[group])
    return numeric, categorical


class C9Preprocessor(BaseEstimator, TransformerMixin):
    """Fold-local preprocessing for C6/C7/C9 feature groups."""

    def __init__(
        self,
        groups: tuple[str, ...] | list[str] | None = None,
        *,
        scale_numeric: bool = True,
        collapse_no_internet: bool = False,
    ) -> None:
        """Store group and transformation choices."""
        self.groups = tuple(groups or ())
        self.scale_numeric = scale_numeric
        self.collapse_no_internet = collapse_no_internet
        self.transformer_ = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Coerce numeric fields and append deterministic engineered columns."""
        prepared = add_c9_features(X)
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

    def fit(self, X: pd.DataFrame, y: Any = None) -> C9Preprocessor:
        """Fit imputation, scaling and encoding only on supplied rows."""
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        prepared = self._prepare(X)
        numeric, categorical = feature_columns_c9(self.groups)
        numeric_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if self.scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        self.transformer_ = ColumnTransformer(
            transformers=[
                ("numeric", Pipeline(numeric_steps), numeric),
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
