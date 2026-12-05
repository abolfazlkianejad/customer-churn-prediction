"""Dataset validation: explicit rules, detailed reports, no silent row removal."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smartpredict.core.exceptions import DataValidationError
from smartpredict.core.logging import get_logger
from smartpredict.core.paths import ensure_directory
from smartpredict.data.schema import DatasetSchema

logger = get_logger(__name__)

_EXAMPLE_LIMIT = 5


class Severity(StrEnum):
    """Severity of a validation finding."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class ValidationIssue:
    """One validation finding with context for debugging."""

    code: str
    severity: Severity
    message: str
    column: str | None = None
    affected_rows: int = 0
    examples: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the finding."""
        return {
            "code": self.code,
            "severity": str(self.severity),
            "message": self.message,
            "column": self.column,
            "affected_rows": self.affected_rows,
            "examples": list(self.examples),
        }


@dataclass(frozen=True)
class ColumnSummary:
    """Post-coercion summary of one dataset column."""

    name: str
    declared_type: str
    observed_dtype: str
    missing_values: int
    unique_values: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the summary."""
        return {
            "name": self.name,
            "declared_type": self.declared_type,
            "observed_dtype": self.observed_dtype,
            "missing_values": self.missing_values,
            "unique_values": self.unique_values,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Complete outcome of validating one dataset."""

    dataset_name: str
    source_path: str
    validated_at: str
    n_rows: int
    n_columns: int
    issues: tuple[ValidationIssue, ...]
    columns: tuple[ColumnSummary, ...]

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        """Return all blocking findings."""
        return tuple(issue for issue in self.issues if issue.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        """Return all non-blocking findings."""
        return tuple(
            issue for issue in self.issues if issue.severity is Severity.WARNING
        )

    @property
    def is_valid(self) -> bool:
        """Return whether the dataset has no blocking findings."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the report."""
        return {
            "dataset_name": self.dataset_name,
            "source_path": self.source_path,
            "validated_at": self.validated_at,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "is_valid": self.is_valid,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "issues": [issue.to_dict() for issue in self.issues],
            "columns": [column.to_dict() for column in self.columns],
        }

    def save_json(self, path: str | Path) -> Path:
        """Write the report to a JSON file.

        Args:
            path: Destination path.

        Returns:
            Path of the written report.

        """
        destination = Path(path)
        ensure_directory(destination.parent)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return destination

    def raise_if_invalid(self) -> None:
        """Raise when the report contains blocking findings.

        Raises:
            DataValidationError: If any error-severity issue was found.

        """
        if self.errors:
            codes = sorted({issue.code for issue in self.errors})
            msg = (
                f"Dataset validation failed with {len(self.errors)} error(s): "
                f"{', '.join(codes)}"
            )
            raise DataValidationError(msg)


def _examples(values: pd.Series, limit: int = _EXAMPLE_LIMIT) -> tuple[str, ...]:
    """Return up to ``limit`` distinct string examples from a series."""
    return tuple(str(value) for value in values.dropna().unique()[:limit])


def _row_examples(mask: pd.Series, limit: int = _EXAMPLE_LIMIT) -> tuple[str, ...]:
    """Return up to ``limit`` row labels where a boolean mask is true."""
    return tuple(str(label) for label in mask[mask].index[:limit])


def coerce_types(
    frame: pd.DataFrame, schema: DatasetSchema, *, require_target: bool = True
) -> tuple[pd.DataFrame, list[ValidationIssue]]:
    """Convert declared columns to their declared types without dropping rows.

    Blank strings in numeric columns become missing values and are reported as
    warnings (``BLANK_NUMERIC``); non-numeric tokens are reported as errors.

    Args:
        frame: Raw dataframe loaded as strings.
        schema: Dataset schema with declared column types.
        require_target: Whether target-column checks apply. Inference batches
            may omit the target or contain only one class.

    Returns:
        Copy of the frame with coerced columns and the coercion findings.

    """
    result = frame.copy()
    issues: list[ValidationIssue] = []

    for column in schema.numeric_columns:
        if column not in result.columns:
            continue
        raw = result[column].astype("string").str.strip()
        blank = raw.isna() | raw.eq("")
        converted = pd.to_numeric(raw.mask(blank, pd.NA), errors="coerce")
        invalid = converted.isna() & ~blank

        if blank.any():
            issues.append(
                ValidationIssue(
                    code="BLANK_NUMERIC",
                    severity=Severity.WARNING,
                    message=(
                        f"Column '{column}' contains blank strings; they are kept "
                        "as missing values for training-only imputation."
                    ),
                    column=column,
                    affected_rows=int(blank.sum()),
                    examples=_row_examples(blank),
                )
            )
        if invalid.any():
            issues.append(
                ValidationIssue(
                    code="INVALID_NUMERIC",
                    severity=Severity.ERROR,
                    message=f"Column '{column}' contains non-numeric values.",
                    column=column,
                    affected_rows=int(invalid.sum()),
                    examples=_examples(raw[invalid]),
                )
            )
        result[column] = converted

    text_columns = [*schema.categorical_columns, schema.id_column]
    if require_target:
        text_columns.append(schema.target_column)
    for column in dict.fromkeys(text_columns):
        if column not in result.columns:
            continue
        raw = result[column].astype("string").str.strip()
        blank = raw.isna() | raw.eq("")
        if blank.any():
            issues.append(
                ValidationIssue(
                    code="MISSING_VALUES",
                    severity=Severity.ERROR,
                    message=f"Column '{column}' contains missing values.",
                    column=column,
                    affected_rows=int(blank.sum()),
                    examples=_row_examples(blank),
                )
            )
        result[column] = raw.mask(blank, pd.NA)

    return result, issues


def _build_summaries(
    frame: pd.DataFrame, schema: DatasetSchema
) -> tuple[ColumnSummary, ...]:
    """Summarize every column present in the frame."""
    summaries: list[ColumnSummary] = []
    for column in frame.columns:
        series = frame[column]
        summaries.append(
            ColumnSummary(
                name=str(column),
                declared_type=schema.declared_type(str(column)),
                observed_dtype=str(series.dtype),
                missing_values=int(series.isna().sum()),
                unique_values=int(series.nunique(dropna=True)),
            )
        )
    return tuple(summaries)


def validate_dataset(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    *,
    source_path: str = "",
    require_target: bool = True,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Coerce and validate a dataset, preserving every input row.

    Args:
        frame: Raw dataframe loaded by :func:`smartpredict.data.loader.load_csv`.
        schema: Dataset schema to validate against.
        source_path: Source file path recorded in the report.
        require_target: Whether target-specific rules apply. Set to ``False``
            for inference batches, which need feature validation only.

    Returns:
        Coerced dataframe (same number of rows) and the validation report.

    """
    coerced, issues = coerce_types(frame, schema, require_target=require_target)

    def build_report() -> ValidationReport:
        """Create a report from the findings collected so far."""
        return ValidationReport(
            dataset_name=schema.name,
            source_path=source_path,
            validated_at=datetime.now(tz=UTC).isoformat(),
            n_rows=int(frame.shape[0]),
            n_columns=int(frame.shape[1]),
            issues=tuple(issues),
            columns=_build_summaries(coerced, schema),
        )

    if frame.empty:
        issues.append(
            ValidationIssue(
                code="EMPTY_DATASET",
                severity=Severity.ERROR,
                message="Dataset contains no rows.",
            )
        )
        return coerced, build_report()

    expected_columns = (
        schema.expected_columns
        if require_target
        else tuple(
            column
            for column in schema.expected_columns
            if column != schema.target_column
        )
    )
    missing_columns = [
        column for column in expected_columns if column not in coerced.columns
    ]
    if missing_columns:
        issues.append(
            ValidationIssue(
                code="MISSING_COLUMNS",
                severity=Severity.ERROR,
                message=f"Required columns are missing: {sorted(missing_columns)}",
                affected_rows=len(missing_columns),
                examples=tuple(sorted(missing_columns)),
            )
        )
        return coerced, build_report()

    extra_columns = [
        str(column)
        for column in coerced.columns
        if str(column) not in schema.expected_columns
    ]
    if extra_columns:
        issues.append(
            ValidationIssue(
                code="UNEXPECTED_COLUMNS",
                severity=Severity.WARNING,
                message=(
                    "Columns not declared in the schema are ignored: "
                    f"{extra_columns}"
                ),
                affected_rows=len(extra_columns),
                examples=tuple(extra_columns),
            )
        )

    identifiers = coerced[schema.id_column].astype("string")
    duplicates = identifiers.duplicated(keep=False) & identifiers.notna()
    if duplicates.any():
        issues.append(
            ValidationIssue(
                code="DUPLICATE_ID",
                severity=Severity.ERROR,
                message=f"Column '{schema.id_column}' contains duplicate customer IDs.",
                column=schema.id_column,
                affected_rows=int(duplicates.sum()),
                examples=_examples(identifiers[duplicates]),
            )
        )

    for column, (lower, upper) in schema.numeric_ranges.items():
        if column not in coerced.columns:
            continue
        values = pd.to_numeric(coerced[column], errors="coerce")
        non_finite = values.isin([np.inf, -np.inf])
        if non_finite.any():
            issues.append(
                ValidationIssue(
                    code="INVALID_NUMERIC",
                    severity=Severity.ERROR,
                    message=f"Column '{column}' contains infinite values.",
                    column=column,
                    affected_rows=int(non_finite.sum()),
                    examples=_examples(values[non_finite]),
                )
            )
        out_of_range = values.notna() & ~non_finite & (
            (values < lower) | (values > upper)
        )
        if out_of_range.any():
            issues.append(
                ValidationIssue(
                    code="NUMERIC_OUT_OF_RANGE",
                    severity=Severity.ERROR,
                    message=(
                        f"Column '{column}' has values outside [{lower}, {upper}]."
                    ),
                    column=column,
                    affected_rows=int(out_of_range.sum()),
                    examples=_examples(values[out_of_range]),
                )
            )

    for column, allowed in schema.allowed_categories.items():
        if column not in coerced.columns:
            continue
        observed = coerced[column].astype("string").str.strip()
        invalid = observed.notna() & ~observed.isin(allowed)
        if invalid.any():
            issues.append(
                ValidationIssue(
                    code="UNEXPECTED_CATEGORY",
                    severity=Severity.ERROR,
                    message=(
                        f"Column '{column}' has values outside the configured domain."
                    ),
                    column=column,
                    affected_rows=int(invalid.sum()),
                    examples=_examples(observed[invalid]),
                )
            )

    if require_target:
        target = coerced[schema.target_column].astype("string")
        invalid_target = target.notna() & ~target.isin(
            [schema.positive_label, schema.negative_label]
        )
        if invalid_target.any():
            issues.append(
                ValidationIssue(
                    code="INVALID_TARGET",
                    severity=Severity.ERROR,
                    message=(
                        f"Column '{schema.target_column}' must contain only "
                        f"'{schema.positive_label}' or '{schema.negative_label}'."
                    ),
                    column=schema.target_column,
                    affected_rows=int(invalid_target.sum()),
                    examples=_examples(target[invalid_target]),
                )
            )

    for column in (
        *schema.numeric_columns,
        *schema.categorical_columns,
        schema.id_column,
        schema.target_column,
    ):
        if column not in coerced.columns:
            continue
        series = coerced[column]
        if column in schema.numeric_columns:
            consistent = pd.api.types.is_numeric_dtype(series)
        else:
            consistent = pd.api.types.is_object_dtype(
                series
            ) or pd.api.types.is_string_dtype(series)
        if not consistent:
            issues.append(
                ValidationIssue(
                    code="INCONSISTENT_DTYPE",
                    severity=Severity.ERROR,
                    message=(
                        f"Column '{column}' has dtype {series.dtype}, which does not "
                        f"match its declared type '{schema.declared_type(column)}'."
                    ),
                    column=column,
                    affected_rows=int(frame.shape[0]),
                )
            )

    if require_target:
        class_counts = target.value_counts()
        positive_count = int(class_counts.get(schema.positive_label, 0))
        negative_count = int(class_counts.get(schema.negative_label, 0))
        if positive_count < 2 or negative_count < 2:
            issues.append(
                ValidationIssue(
                    code="INSUFFICIENT_CLASS_SAMPLES",
                    severity=Severity.ERROR,
                    message=(
                        "Both target classes need at least two rows for a "
                        f"stratified split; got positive={positive_count}, "
                        f"negative={negative_count}."
                    ),
                    column=schema.target_column,
                    affected_rows=positive_count + negative_count,
                )
            )

    report = build_report()
    logger.info(
        "Validation finished: %s error(s), %s warning(s), %s row(s) preserved",
        len(report.errors),
        len(report.warnings),
        report.n_rows,
    )
    return coerced, report
