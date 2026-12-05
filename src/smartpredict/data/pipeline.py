"""End-to-end data preparation orchestration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from smartpredict.config.loader import load_dataset_spec, load_training_config
from smartpredict.config.schema import DatasetSpec
from smartpredict.config.settings import get_settings
from smartpredict.core.logging import get_logger
from smartpredict.core.paths import PROJECT_ROOT, resolve_path
from smartpredict.data.loader import DatasetMetadata, load_csv
from smartpredict.data.schema import DatasetSchema
from smartpredict.data.splitter import (
    SplitResult,
    save_split_metadata,
    stratified_split,
)
from smartpredict.data.validation import ValidationReport, validate_dataset

logger = get_logger(__name__)


@dataclass(frozen=True)
class DataPipelineResult:
    """All artifacts produced by one data preparation run."""

    spec: DatasetSpec
    load_metadata: DatasetMetadata
    validation_report: ValidationReport
    split: SplitResult
    output_paths: dict[str, str]


def run_data_pipeline(
    *,
    data_config: str | Path | None = None,
    train_config: str | Path | None = None,
    output_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    strict: bool = True,
    base_dir: Path | None = None,
) -> DataPipelineResult:
    """Load, validate, split, and persist the configured dataset.

    Args:
        data_config: Path to ``data.yaml``.
        train_config: Path to ``train.yaml``.
        output_dir: Destination for processed split CSV files.
        reports_dir: Destination for validation and split metadata JSON files.
        strict: Raise on validation errors instead of continuing.
        base_dir: Base directory for relative configuration paths.

    Returns:
        Dataset specification, metadata, validation report, split, and paths.

    """
    spec = load_dataset_spec(data_config, base_dir=base_dir)
    training_config = load_training_config(
        data_config, train_config, base_dir=base_dir
    )

    loaded = load_csv(spec.raw_path)
    schema = DatasetSchema.from_spec(spec)
    coerced, report = validate_dataset(
        loaded.frame, schema, source_path=loaded.metadata.path
    )

    if strict:
        report.raise_if_invalid()

    split = stratified_split(
        coerced, spec, seed=training_config.data.split.seed
    )

    processed_dir = (
        resolve_path(output_dir) if output_dir else PROJECT_ROOT / "data" / "processed"
    )
    reports_path = (
        resolve_path(reports_dir) if reports_dir else get_settings().reports_dir
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    output_paths: dict[str, str] = {}
    for name, subset in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        destination = processed_dir / f"{name}.csv"
        subset.to_csv(destination, index=False)
        output_paths[name] = str(destination)

    output_paths["validation_report"] = str(
        report.save_json(reports_path / "validation_report.json")
    )
    output_paths["split_metadata"] = str(
        save_split_metadata(split.metadata, reports_path / "split_metadata.json")
    )
    dataset_metadata_path = reports_path / "dataset_metadata.json"
    dataset_metadata_path.write_text(
        json.dumps(loaded.metadata.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    output_paths["dataset_metadata"] = str(dataset_metadata_path)

    logger.info("Data pipeline finished; outputs: %s", sorted(output_paths))
    return DataPipelineResult(
        spec=spec,
        load_metadata=loaded.metadata,
        validation_report=report,
        split=split,
        output_paths=output_paths,
    )
