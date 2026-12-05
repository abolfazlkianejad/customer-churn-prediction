"""CSV ingestion with encoding handling and dataset metadata extraction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from smartpredict.core.exceptions import DataError
from smartpredict.core.logging import get_logger
from smartpredict.core.paths import resolve_path

logger = get_logger(__name__)

DEFAULT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
DEFAULT_DELIMITER = ","


@dataclass(frozen=True)
class DatasetMetadata:
    """Descriptive and reproducibility metadata for one loaded CSV file."""

    path: str
    file_name: str
    file_size_bytes: int
    sha256: str
    encoding: str
    delimiter: str
    n_rows: int
    n_columns: int
    raw_columns: tuple[str, ...]
    columns: tuple[str, ...]
    renamed_columns: dict[str, str]
    inferred_dtypes: dict[str, str]
    loaded_at: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the metadata."""
        return {
            "path": self.path,
            "file_name": self.file_name,
            "file_size_bytes": self.file_size_bytes,
            "sha256": self.sha256,
            "encoding": self.encoding,
            "delimiter": self.delimiter,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "raw_columns": list(self.raw_columns),
            "columns": list(self.columns),
            "renamed_columns": dict(self.renamed_columns),
            "inferred_dtypes": dict(self.inferred_dtypes),
            "loaded_at": self.loaded_at,
        }


@dataclass(frozen=True)
class DatasetLoadResult:
    """Raw dataframe together with the metadata captured at load time."""

    frame: pd.DataFrame
    metadata: DatasetMetadata


def normalize_column_name(name: str) -> str:
    """Strip and collapse whitespace in a CSV header.

    Args:
        name: Raw column name.

    Returns:
        Normalized column name with single spaces.

    """
    return " ".join(str(name).split())


def _detect_encoding(path: Path, candidates: tuple[str, ...]) -> str:
    """Return the first encoding that can decode the whole file.

    Args:
        path: CSV file path.
        candidates: Encodings to try, in priority order.

    Returns:
        The first successful encoding.

    Raises:
        DataError: If none of the candidate encodings can decode the file.

    """
    for encoding in candidates:
        try:
            with path.open("r", encoding=encoding, errors="strict") as handle:
                handle.read()
        except UnicodeError:
            continue
        return encoding
    msg = f"None of the configured encodings can decode {path}: {list(candidates)}"
    raise DataError(msg)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest of a file.

    Args:
        path: File to hash.

    Returns:
        Hexadecimal digest string.

    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def infer_dtypes(frame: pd.DataFrame) -> dict[str, str]:
    """Inspect raw string columns without modifying the dataframe.

    Args:
        frame: Raw dataframe loaded with all values as strings.

    Returns:
        Mapping from column name to ``integer``, ``float``, ``string``, or
        ``empty``.

    """
    inferred: dict[str, str] = {}
    for column in frame.columns:
        values = frame[column].astype("string").str.strip()
        non_blank = values[values.ne("") & values.notna()]
        if non_blank.empty:
            inferred[column] = "empty"
            continue
        numeric = pd.to_numeric(non_blank, errors="coerce")
        if numeric.notna().all():
            inferred[column] = (
                "integer" if pd.api.types.is_integer_dtype(numeric) else "float"
            )
        else:
            inferred[column] = "string"
    return inferred


def load_csv(
    path: str | Path,
    *,
    encoding: str | None = None,
    encoding_candidates: tuple[str, ...] = DEFAULT_ENCODINGS,
    delimiter: str = DEFAULT_DELIMITER,
    normalize_columns: bool = True,
) -> DatasetLoadResult:
    """Load a CSV file as raw strings and capture dataset metadata.

    Values are deliberately not converted here: type coercion and validation
    happen in the validation layer so that invalid values are visible.

    Args:
        path: Absolute path or path relative to the project root.
        encoding: Fixed encoding to use. ``None`` triggers automatic detection.
        encoding_candidates: Encodings tried in order during detection.
        delimiter: CSV field delimiter.
        normalize_columns: Whether to strip header whitespace.

    Returns:
        Raw dataframe and its load metadata.

    Raises:
        DataError: If the file is missing, unsupported, empty, or unreadable.

    """
    csv_path = resolve_path(path)
    if not csv_path.exists():
        msg = f"Dataset file does not exist: {csv_path}"
        raise DataError(msg)
    if not csv_path.is_file():
        msg = f"Dataset path is not a file: {csv_path}"
        raise DataError(msg)
    if csv_path.suffix.lower() != ".csv":
        msg = f"Dataset file must be a CSV file, got: {csv_path.suffix!r}"
        raise DataError(msg)
    if csv_path.stat().st_size == 0:
        msg = f"Dataset file is empty: {csv_path}"
        raise DataError(msg)

    selected_encoding = encoding or _detect_encoding(csv_path, encoding_candidates)
    try:
        frame = pd.read_csv(
            csv_path,
            encoding=selected_encoding,
            sep=delimiter,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
        )
    except (
        OSError,
        UnicodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        msg = f"Could not read CSV file {csv_path}: {exc}"
        raise DataError(msg) from exc

    raw_columns = tuple(str(column) for column in frame.columns)
    renamed_columns: dict[str, str] = {}
    if normalize_columns:
        normalized = {column: normalize_column_name(column) for column in raw_columns}
        if len(set(normalized.values())) != len(normalized):
            msg = (
                "CSV header contains duplicate columns after normalization: "
                f"{csv_path}"
            )
            raise DataError(msg)
        renamed_columns = {
            raw: new for raw, new in normalized.items() if raw != new
        }
        frame.columns = [normalized[column] for column in raw_columns]

    metadata = DatasetMetadata(
        path=str(csv_path),
        file_name=csv_path.name,
        file_size_bytes=csv_path.stat().st_size,
        sha256=_sha256(csv_path),
        encoding=selected_encoding,
        delimiter=delimiter,
        n_rows=int(frame.shape[0]),
        n_columns=int(frame.shape[1]),
        raw_columns=raw_columns,
        columns=tuple(str(column) for column in frame.columns),
        renamed_columns=renamed_columns,
        inferred_dtypes=infer_dtypes(frame),
        loaded_at=datetime.now(tz=UTC).isoformat(),
    )
    logger.info(
        "Loaded %s rows and %s columns from %s",
        metadata.n_rows,
        metadata.n_columns,
        csv_path,
    )
    return DatasetLoadResult(frame=frame, metadata=metadata)
