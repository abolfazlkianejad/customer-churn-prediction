"""Runtime dataset schema derived from the declarative dataset contract."""

from __future__ import annotations

from dataclasses import dataclass

from smartpredict.config.schema import DatasetSpec


@dataclass(frozen=True)
class DatasetSchema:
    """Column-level contract used by the validation and preprocessing layers."""

    name: str
    expected_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    id_column: str
    target_column: str
    positive_label: str
    negative_label: str
    numeric_ranges: dict[str, tuple[float, float]]
    allowed_categories: dict[str, tuple[str, ...]]

    @classmethod
    def from_spec(cls, spec: DatasetSpec) -> DatasetSchema:
        """Build a runtime schema from a loaded dataset specification.

        Args:
            spec: Validated dataset configuration.

        Returns:
            Runtime dataset schema.

        """
        return cls(
            name=spec.name,
            expected_columns=spec.expected_columns,
            numeric_columns=spec.numeric_columns,
            categorical_columns=spec.categorical_columns,
            id_column=spec.id_column,
            target_column=spec.target_column,
            positive_label=spec.positive_label,
            negative_label=spec.negative_label,
            numeric_ranges=dict(spec.numeric_ranges),
            allowed_categories=dict(spec.allowed_categories),
        )

    def declared_type(self, column: str) -> str:
        """Return the declared type of a column.

        Args:
            column: Column name.

        Returns:
            One of ``numeric``, ``categorical``, ``identifier``, ``target``, or
            ``unknown``.

        """
        if column == self.id_column:
            return "identifier"
        if column == self.target_column:
            return "target"
        if column in self.numeric_columns:
            return "numeric"
        if column in self.categorical_columns:
            return "categorical"
        return "unknown"
