"""Diagnostic false-positive / false-negative error analysis on locked test data.

This script is strictly diagnostic. It inspects misclassified records produced by
an already-validated model bundle without tuning hyperparameters, selecting a
decision threshold, or modifying model or feature artifacts.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smartpredict.config.schema import DatasetSpec
from smartpredict.core.exceptions import DataError, SmartPredictError
from smartpredict.core.logging import configure_logging, get_logger
from smartpredict.core.paths import REPORTS_DIR
from smartpredict.data.loader import load_csv
from smartpredict.data.schema import DatasetSchema
from smartpredict.data.splitter import stratified_split
from smartpredict.data.validation import validate_dataset
from smartpredict.features.preprocessor import add_engineered_features
from smartpredict.models.inference import predict_from_raw
from smartpredict.models.loader import ValidatedModelBundle, load_validated_bundle
from smartpredict.models.prediction import binary_targets

logger = get_logger(__name__)

DEFAULT_ERROR_ANALYSIS_FILENAME = "error_analysis.json"
DIAGNOSTIC_RAW_COLUMNS: tuple[str, ...] = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling",
)
DIAGNOSTIC_ENGINEERED_COLUMNS: tuple[str, ...] = (
    "avg_monthly_charge",
    "active_services_count",
    "is_month_to_month",
    "is_electronic_check",
    "has_internet_service",
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for diagnostic error analysis."""
    parser = argparse.ArgumentParser(
        prog="python scripts/error_analysis.py",
        description=(
            "Run diagnostic error analysis on a saved model bundle and locked "
            "test split without tuning or modifying artifacts."
        ),
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        help=(
            "Optional path to the persisted test CSV file. Defaults to the "
            "configured processed test split (<data_directory>/test.csv)."
        ),
    )
    parser.add_argument(
        "--allow-reconstructed-split",
        action="store_true",
        help=(
            "Explicitly reconstruct a stratified test split from raw data "
            "only if the persisted test split is unavailable. Reconstructed "
            "outputs are labeled as non-identical to the locked test set."
        ),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        help="Optional directory overriding the saved model bundle location.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        help="Optional directory overriding saved model report inputs.",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        help="Optional directory overriding configuration YAML files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORTS_DIR / DEFAULT_ERROR_ANALYSIS_FILENAME,
        help=(
            "Destination JSON path (defaults to "
            "artifacts/reports/error_analysis.json)."
        ),
    )
    return parser


def _safe_json_scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars into clean JSON-serializable values."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        val = float(value)
        return None if not np.isfinite(val) else round(val, 6)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _expected_test_row_count(bundle: ValidatedModelBundle) -> int | None:
    """Return the persisted test split row count recorded in bundle metadata."""
    data_sizes = bundle.metadata.get("data_sizes")
    if not isinstance(data_sizes, dict):
        return None
    expected = data_sizes.get("test")
    if isinstance(expected, bool) or not isinstance(expected, int):
        return None
    return expected


def _expected_dataset_fingerprint(bundle: ValidatedModelBundle) -> str | None:
    """Return the raw dataset SHA-256 recorded in bundle metadata, if present."""
    dataset_section = bundle.metadata.get("dataset")
    if not isinstance(dataset_section, dict):
        return None
    fingerprint = dataset_section.get("fingerprint_sha256")
    return fingerprint if isinstance(fingerprint, str) and fingerprint else None


def _load_locked_test_frame(
    bundle: ValidatedModelBundle,
    *,
    test_data: Path | None = None,
    allow_reconstructed_split: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the persisted test split associated with the evaluated bundle.

    By default, silent regeneration from raw data is prohibited so that
    reconstructed splits are never presented as the original locked test set.
    """
    spec: DatasetSpec = bundle.spec
    schema = DatasetSchema.from_spec(spec)
    expected_test_rows = _expected_test_row_count(bundle)

    if test_data is not None:
        loaded = load_csv(test_data)
        coerced, report = validate_dataset(
            loaded.frame, schema, source_path=loaded.metadata.path
        )
        report.raise_if_invalid()
        matches_count = (
            None if expected_test_rows is None else len(coerced) == expected_test_rows
        )
        return coerced, {
            "source": "explicit_test_csv",
            "path": str(loaded.metadata.path),
            "is_persisted_locked_split": False,
            "reconstructed": False,
            "matches_metadata_test_count": matches_count,
            "expected_metadata_test_count": expected_test_rows,
        }

    processed_test = bundle.config.optimization.data_directory / "test.csv"
    if processed_test.is_file():
        loaded = load_csv(processed_test)
        # The evaluated bundle metadata is the authority for the locked split.
        # Verify its integrity and the persisted split's identity before schema
        # or class-sufficiency validation so a truncated split reports the
        # specific mismatch rather than a downstream class-count error.
        if expected_test_rows is not None and expected_test_rows <= 0:
            msg = (
                "Evaluated bundle metadata declares an invalid persisted test "
                f"row count ({expected_test_rows}). Refusing to run error analysis."
            )
            raise DataError(msg)
        if expected_test_rows is not None and len(loaded.frame) != expected_test_rows:
            msg = (
                f"Persisted test split at {processed_test} has "
                f"{len(loaded.frame)} rows, which does not match the evaluated "
                f"bundle metadata ({expected_test_rows} rows). Refusing to run "
                "error analysis on a mismatched test split."
            )
            raise DataError(msg)
        coerced, report = validate_dataset(
            loaded.frame, schema, source_path=loaded.metadata.path
        )
        report.raise_if_invalid()
        # Validation can drop rows; confirm the usable frame still matches the
        # evaluated bundle before any diagnostic analysis begins.
        if expected_test_rows is not None and len(coerced) != expected_test_rows:
            msg = (
                f"Validated persisted test split at {processed_test} has "
                f"{len(coerced)} rows, which does not match the evaluated bundle "
                f"metadata ({expected_test_rows} rows). Refusing to run error "
                "analysis on a mismatched test split."
            )
            raise DataError(msg)
        return coerced, {
            "source": "persisted_test_split",
            "path": str(loaded.metadata.path),
            "is_persisted_locked_split": True,
            "reconstructed": False,
            "matches_metadata_test_count": (
                None if expected_test_rows is None else True
            ),
            "expected_metadata_test_count": expected_test_rows,
        }

    if not allow_reconstructed_split:
        msg = (
            f"Persisted test split not found at {processed_test}. Error analysis "
            "refuses to silently regenerate a split from raw data. Provide the "
            "exact persisted test split via --test-data, regenerate the "
            "persisted splits via 'python -m smartpredict.cli.prepare_data', or "
            "pass --allow-reconstructed-split explicitly to label a "
            "reconstructed split as non-identical to the original locked test set."
        )
        raise DataError(msg)

    if not spec.raw_path.is_file():
        msg = (
            f"Cannot reconstruct test split: persisted test split is missing at "
            f"{processed_test} and raw dataset does not exist at {spec.raw_path}."
        )
        raise DataError(msg)

    loaded = load_csv(spec.raw_path)
    expected_sha = _expected_dataset_fingerprint(bundle)
    if expected_sha is not None and loaded.metadata.sha256 != expected_sha:
        msg = (
            f"Raw dataset SHA-256 at {spec.raw_path} ({loaded.metadata.sha256}) "
            f"does not match the evaluated bundle fingerprint ({expected_sha}). "
            "Refusing split reconstruction."
        )
        raise DataError(msg)

    coerced, report = validate_dataset(
        loaded.frame, schema, source_path=loaded.metadata.path
    )
    report.raise_if_invalid()
    split = stratified_split(coerced, spec, seed=spec.split.seed)
    reconstructed = split.test.reset_index(drop=True)
    if expected_test_rows is not None and len(reconstructed) != expected_test_rows:
        msg = (
            f"Reconstructed test split produced {len(reconstructed)} rows, "
            f"expected {expected_test_rows} from bundle metadata."
        )
        raise DataError(msg)

    logger.warning(
        "Using explicitly reconstructed test split from %s; results are not "
        "guaranteed identical to the original persisted locked test split.",
        spec.raw_path,
    )
    return reconstructed, {
        "source": "reconstructed_raw_stratified_split",
        "path": str(loaded.metadata.path),
        "is_persisted_locked_split": False,
        "reconstructed": True,
        "matches_metadata_test_count": (
            None if expected_test_rows is None else True
        ),
        "expected_metadata_test_count": expected_test_rows,
        "reconstruction_warning": (
            "Explicitly reconstructed via stratified_split from raw data because "
            "the persisted test split was unavailable; results are NOT guaranteed "
            "identical to the original locked test evaluation."
        ),
    }


def _diagnostic_features_for_row(row: pd.Series) -> dict[str, Any]:
    """Extract safe, non-PII diagnostic fields for one misclassified record."""
    features: dict[str, Any] = {}
    for column in (*DIAGNOSTIC_RAW_COLUMNS, *DIAGNOSTIC_ENGINEERED_COLUMNS):
        if column in row.index:
            features[column] = _safe_json_scalar(row[column])
    return features


def _group_error_breakdown(
    frame: pd.DataFrame,
    fp_mask: np.ndarray,
    fn_mask: np.ndarray,
    column: str,
) -> dict[str, dict[str, int]]:
    """Summarize total rows, false positives, and false negatives per category."""
    if column not in frame.columns:
        return {}
    labels = frame[column].fillna("missing").astype(str)
    breakdown: dict[str, dict[str, int]] = {}
    for category in sorted(labels.unique()):
        cat_mask = labels.to_numpy() == category
        breakdown[category] = {
            "total": int(cat_mask.sum()),
            "false_positives": int((cat_mask & fp_mask).sum()),
            "false_negatives": int((cat_mask & fn_mask).sum()),
        }
    return breakdown


def _numeric_diagnostic_summary(
    frame: pd.DataFrame, mask: np.ndarray
) -> dict[str, dict[str, float | None]]:
    """Compute mean/median summaries for key numeric diagnostics over a subset."""
    summary: dict[str, dict[str, float | None]] = {}
    columns = (
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "avg_monthly_charge",
        "active_services_count",
    )
    subset = frame.loc[mask]
    for column in columns:
        if column not in subset.columns or subset.empty:
            summary[column] = {"mean": None, "median": None}
            continue
        series = pd.to_numeric(subset[column], errors="coerce").dropna()
        if series.empty:
            summary[column] = {"mean": None, "median": None}
        else:
            summary[column] = {
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
            }
    return summary


def build_error_analysis_report(
    bundle: ValidatedModelBundle,
    test_frame: pd.DataFrame,
    *,
    data_source: str | dict[str, Any] = "persisted_test_split",
) -> dict[str, Any]:
    """Run diagnostic inference and produce the structured error analysis JSON."""
    spec = bundle.spec
    if test_frame.empty:
        msg = "Error analysis requires at least one test record."
        raise DataError(msg)
    if spec.target_column not in test_frame.columns:
        msg = (
            f"Test dataset is missing required target column "
            f"'{spec.target_column}'."
        )
        raise DataError(msg)

    source_meta: dict[str, Any] = (
        dict(data_source)
        if isinstance(data_source, dict)
        else {
            "source": str(data_source),
            "is_persisted_locked_split": data_source == "persisted_test_split",
            "reconstructed": False,
        }
    )

    raw_inputs = test_frame.drop(columns=[spec.target_column])
    inference = predict_from_raw(
        raw_inputs,
        spec,
        bundle.preprocessor,
        bundle.model,
        threshold=bundle.threshold,
    )

    y_true = binary_targets(test_frame[spec.target_column], spec.positive_label)
    y_pred = np.asarray(inference.labels, dtype=int)
    if inference.probabilities is not None:
        y_prob = np.asarray(inference.probabilities, dtype=float)
    else:
        y_prob = y_pred.astype(float)

    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    tp_count = int(((y_true == 1) & (y_pred == 1)).sum())
    tn_count = int(((y_true == 0) & (y_pred == 0)).sum())
    fp_count = int(fp_mask.sum())
    fn_count = int(fn_mask.sum())
    total_count = int(len(y_true))

    enriched = add_engineered_features(test_frame.reset_index(drop=True))
    if spec.id_column in enriched.columns:
        customer_ids = []
        for idx, raw_id in enumerate(enriched[spec.id_column].tolist()):
            safe_id = _safe_json_scalar(raw_id)
            text_id = str(safe_id).strip() if safe_id is not None else ""
            customer_ids.append(text_id if text_id else f"row-{idx}")
    else:
        customer_ids = [f"row-{idx}" for idx in range(total_count)]
    raw_targets = enriched[spec.target_column].astype(str).tolist()

    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    for idx in range(total_count):
        if not (fp_mask[idx] or fn_mask[idx]):
            continue
        prob = round(float(y_prob[idx]), 6)
        record = {
            "customer_id": customer_ids[idx],
            "actual_label": int(y_true[idx]),
            "actual_raw_label": raw_targets[idx],
            "predicted_label": int(y_pred[idx]),
            "predicted_probability": prob,
            "threshold_margin": round(prob - float(bundle.threshold), 6),
            "diagnostic_features": _diagnostic_features_for_row(enriched.iloc[idx]),
        }
        if fp_mask[idx]:
            false_positives.append(record)
        else:
            false_negatives.append(record)

    false_positives.sort(
        key=lambda item: float(item["predicted_probability"]), reverse=True
    )
    false_negatives.sort(key=lambda item: float(item["predicted_probability"]))

    is_reconstructed = bool(source_meta.get("reconstructed", False))
    governance_payload: dict[str, Any] = {
        "test_used_for_tuning": False,
        "test_used_for_threshold_selection": False,
        "test_used_for_feature_selection": False,
        "persisted_test_split_verified": bool(
            source_meta.get("is_persisted_locked_split", False)
        ),
        "reconstructed_from_raw": is_reconstructed,
        "note": (
            "Diagnostic inspection of the locked bundle on test records; "
            "parameters and threshold remain unchanged."
        ),
    }
    if is_reconstructed:
        governance_payload["split_integrity_notice"] = (
            "EXPLICITLY RECONSTRUCTED SPLIT: Not guaranteed identical to the "
            "original persisted locked test evaluation."
        )

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "diagnostic_only": True,
        "governance": governance_payload,
        "model": {
            "selected_model": bundle.selected_model,
            "decision_threshold": float(bundle.threshold),
            "feature_count": len(bundle.feature_names),
        },
        "dataset": {
            **source_meta,
            "total_records": total_count,
            "positive_records": int((y_true == 1).sum()),
            "negative_records": int((y_true == 0).sum()),
        },
        "summary": {
            "false_positives_count": fp_count,
            "false_negatives_count": fn_count,
            "true_positives_count": tp_count,
            "true_negatives_count": tn_count,
            "total_errors": fp_count + fn_count,
            "error_rate": round((fp_count + fn_count) / total_count, 6),
            "false_positive_customer_ids": [
                item["customer_id"] for item in false_positives
            ],
            "false_negative_customer_ids": [
                item["customer_id"] for item in false_negatives
            ],
        },
        "diagnostic_breakdowns": {
            "by_contract": _group_error_breakdown(
                enriched, fp_mask, fn_mask, "Contract"
            ),
            "by_internet_service": _group_error_breakdown(
                enriched, fp_mask, fn_mask, "InternetService"
            ),
            "by_payment_method": _group_error_breakdown(
                enriched, fp_mask, fn_mask, "PaymentMethod"
            ),
            "numeric_profiles": {
                "false_positives": _numeric_diagnostic_summary(enriched, fp_mask),
                "false_negatives": _numeric_diagnostic_summary(enriched, fn_mask),
                "all_test_records": _numeric_diagnostic_summary(
                    enriched, np.ones(total_count, dtype=bool)
                ),
            },
        },
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def run_error_analysis(
    *,
    test_data: Path | None = None,
    allow_reconstructed_split: bool = False,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    configs_dir: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Load validated artifacts, evaluate errors on test data, and save JSON."""
    bundle = load_validated_bundle(
        models_dir=models_dir,
        reports_dir=reports_dir,
        configs_dir=configs_dir,
    )
    test_frame, source_meta = _load_locked_test_frame(
        bundle,
        test_data=test_data,
        allow_reconstructed_split=allow_reconstructed_split,
    )
    report = build_error_analysis_report(
        bundle, test_frame, data_source=source_meta
    )
    destination = output_path or (
        bundle.config.artifacts.reports_dir / DEFAULT_ERROR_ANALYSIS_FILENAME
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "Diagnostic error analysis written: fp=%s fn=%s total=%s source=%s",
        report["summary"]["false_positives_count"],
        report["summary"]["false_negatives_count"],
        report["dataset"]["total_records"],
        report["dataset"]["source"],
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Execute diagnostic error analysis from the CLI."""
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        report = run_error_analysis(
            test_data=args.test_data,
            allow_reconstructed_split=args.allow_reconstructed_split,
            models_dir=args.models_dir,
            reports_dir=args.reports_dir,
            configs_dir=args.configs_dir,
            output_path=args.output,
        )
    except (SmartPredictError, OSError, ValueError) as exc:
        logger.error("Error analysis failed: %s", exc)
        return 1

    print(
        f"records={report['dataset']['total_records']} "
        f"false_positives={report['summary']['false_positives_count']} "
        f"false_negatives={report['summary']['false_negatives_count']} "
        f"source={report['dataset']['source']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
