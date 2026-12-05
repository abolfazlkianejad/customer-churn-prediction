"""Data loading, validation, and splitting layer."""

from smartpredict.data.loader import (
    DatasetLoadResult,
    DatasetMetadata,
    infer_dtypes,
    load_csv,
)
from smartpredict.data.pipeline import DataPipelineResult, run_data_pipeline
from smartpredict.data.schema import DatasetSchema
from smartpredict.data.splitter import (
    SplitResult,
    save_split_metadata,
    stratified_split,
)
from smartpredict.data.validation import ValidationReport, validate_dataset

__all__ = [
    "DataPipelineResult",
    "DatasetLoadResult",
    "DatasetMetadata",
    "DatasetSchema",
    "SplitResult",
    "ValidationReport",
    "infer_dtypes",
    "load_csv",
    "run_data_pipeline",
    "save_split_metadata",
    "stratified_split",
    "validate_dataset",
]
