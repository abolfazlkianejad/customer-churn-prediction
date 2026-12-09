"""End-to-end configuration-driven training workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.compose import ColumnTransformer

from smartpredict.config.loader import load_dataset_spec, load_training_config
from smartpredict.config.schema import DatasetSpec, TrainingConfig
from smartpredict.core.exceptions import (
    ArtifactError,
    DataError,
    ModelTrainingError,
    SmartPredictError,
)
from smartpredict.core.logging import get_logger
from smartpredict.data.loader import DatasetMetadata, load_csv
from smartpredict.data.schema import DatasetSchema
from smartpredict.data.splitter import SplitResult, stratified_split
from smartpredict.data.validation import ValidationReport, validate_dataset
from smartpredict.evaluation.comparison import (
    ModelComparisonReport,
    compare_models,
    select_best_model,
)
from smartpredict.evaluation.final_test_report import (
    THRESHOLD_DEPENDENT_METRICS,
    THRESHOLD_INDEPENDENT_METRICS,
    build_final_test_report,
)
from smartpredict.evaluation.metrics import (
    EvaluationOutput,
    EvaluationResult,
    calibration_summary,
)
from smartpredict.evaluation.plots import generate_evaluation_plots
from smartpredict.evaluation.service import evaluate_model
from smartpredict.features.preprocessor import FeatureSet, fit_transform_features
from smartpredict.models.artifacts import (
    build_artifact_paths,
    build_validation_report_paths,
    ensure_artifacts_writable,
    save_model_bundle,
    save_validation_reports,
)
from smartpredict.models.metadata import (
    DEFAULT_DECISION_THRESHOLD,
    build_model_metadata,
    read_decision_threshold,
)
from smartpredict.models.training import TrainingResult, TrainingService

logger = get_logger(__name__)


def _split_metrics(result: EvaluationResult) -> dict[str, dict[str, float | None]]:
    """Separate cutoff-dependent metrics from ranking/probability metrics."""
    return {
        "threshold_dependent": {
            name: result.metrics.get(name) for name in THRESHOLD_DEPENDENT_METRICS
        },
        "threshold_independent": {
            name: result.metrics.get(name) for name in THRESHOLD_INDEPENDENT_METRICS
        },
    }


def _generalization_report(
    train: EvaluationResult,
    validation: EvaluationResult,
) -> dict[str, Any]:
    """Describe train-versus-validation gaps without asserting overfitting."""
    names = THRESHOLD_DEPENDENT_METRICS + THRESHOLD_INDEPENDENT_METRICS
    gaps: dict[str, float | None] = {}
    for name in names:
        train_value = train.metrics.get(name)
        validation_value = validation.metrics.get(name)
        gaps[name] = (
            None
            if train_value is None or validation_value is None
            else float(validation_value - train_value)
        )
    return {
        "primary_comparison": "validation minus train",
        "train_metrics": dict(train.metrics),
        "validation_metrics": dict(validation.metrics),
        "gaps": gaps,
        "note": (
            "A nonzero gap is evidence to investigate, not proof of overfitting; "
            "sample size, class balance, and fold variability must also be considered."
        ),
    }


@dataclass(frozen=True)
class TrainingWorkflowResult:
    """All in-memory outputs of one training run."""

    spec: DatasetSpec
    config: TrainingConfig
    load_metadata: DatasetMetadata
    validation_report: ValidationReport
    split: SplitResult
    features: FeatureSet
    training_results: tuple[TrainingResult, ...]
    train_results: dict[str, EvaluationResult]
    validation_results: dict[str, EvaluationResult]
    comparison: ModelComparisonReport
    final_test: EvaluationOutput
    artifact_paths: dict[str, str]


def _prepare_training_inputs(
    spec: DatasetSpec, config: TrainingConfig
) -> tuple[
    DatasetMetadata,
    ValidationReport,
    SplitResult,
    FeatureSet,
    ColumnTransformer,
]:
    """Load, validate, split, and preprocess data using Phase 2 components."""
    if not spec.raw_path.is_file():
        msg = f"Dataset file does not exist: {spec.raw_path}"
        raise DataError(msg)

    loaded = load_csv(spec.raw_path)
    schema = DatasetSchema.from_spec(spec)
    coerced, report = validate_dataset(
        loaded.frame, schema, source_path=loaded.metadata.path
    )
    report.raise_if_invalid()

    split = stratified_split(coerced, spec, seed=spec.split.seed)
    features, preprocessor = fit_transform_features(
        split.train,
        split.validation,
        split.test,
        spec,
        config.features,
    )
    return loaded.metadata, report, split, features, preprocessor


def _resolve_decision_threshold(
    decision_threshold: float | None, metadata_path: Path
) -> float:
    """Return the explicit cutoff or preserve the threshold already on disk.

    The training CLI no longer defaults to ``0.5`` because retraining a bundle
    that previously locked a validation-selected threshold would silently
    replace that policy and re-evaluate the test split with the wrong cutoff.
    """
    if decision_threshold is not None:
        return float(decision_threshold)
    if metadata_path.is_file():
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return read_decision_threshold(payload)
        except (OSError, ValueError, ArtifactError) as exc:
            logger.warning(
                "Could not preserve the saved decision threshold from %s: %s: %s",
                metadata_path,
                type(exc).__name__,
                exc,
            )
    return DEFAULT_DECISION_THRESHOLD


def run_training_workflow(
    *,
    data_config: str | Path | None = None,
    train_config: str | Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    plots_dir: Path | None = None,
    overwrite: bool = False,
    registry: Any | None = None,
    decision_threshold: float | None = None,
) -> TrainingWorkflowResult:
    """Train, compare, select, and finally evaluate candidate models.

    Validation data is used only for model selection. The test split is
    evaluated exactly once, after the best model has been chosen.

    Args:
        data_config: Path to ``data.yaml``.
        train_config: Path to ``train.yaml``.
        models_dir: Optional output directory override for model artifacts.
        reports_dir: Optional output directory override for JSON reports.
        plots_dir: Optional output directory override for evaluation plots.
        overwrite: Explicit permission to replace existing artifacts.
        registry: Optional model registry override, mainly useful in tests.
        decision_threshold: Locked policy applied to the isolated test split.
            When omitted, the threshold already saved in the existing bundle is
            preserved; a brand-new bundle falls back to ``0.5``.

    Returns:
        In-memory workflow outputs and persisted artifact paths.

    Raises:
        SmartPredictError: If any stage of the workflow fails.

    """
    spec = load_dataset_spec(data_config)
    config = load_training_config(data_config, train_config)
    paths = build_artifact_paths(
        config.artifacts,
        models_dir=models_dir,
        reports_dir=reports_dir,
        plots_dir=plots_dir,
    )
    effective_threshold = _resolve_decision_threshold(
        decision_threshold, paths["metadata"]
    )
    effective_reports_dir = reports_dir or config.artifacts.reports_dir
    validation_report_paths = build_validation_report_paths(
        config.models.keys(), effective_reports_dir
    )
    ensure_artifacts_writable(paths, overwrite=overwrite)
    ensure_artifacts_writable(validation_report_paths, overwrite=overwrite)

    (
        load_metadata,
        validation_report,
        split,
        features,
        preprocessor,
    ) = _prepare_training_inputs(spec, config)
    logger.info(
        "Prepared data: train=%s validation=%s test=%s",
        split.train.shape[0],
        split.validation.shape[0],
        split.test.shape[0],
    )

    service = TrainingService(registry=registry)
    training_results: list[TrainingResult] = []
    train_results: dict[str, EvaluationResult] = {}
    validation_results: dict[str, EvaluationResult] = {}
    failures: dict[str, str] = {}

    for name, candidate in config.models.items():
        if not candidate.enabled:
            logger.info("Skipping disabled model '%s'", name)
            continue
        try:
            result = service.train(
                name,
                candidate,
                features,
                split.train[spec.target_column],
                split.validation[spec.target_column],
                seed=config.seed,
                positive_label=spec.positive_label,
            )
            train_evaluation = evaluate_model(
                result.model,
                features.train,
                split.train[spec.target_column],
                model_name=name,
                split="train",
                positive_label=spec.positive_label,
            )
            evaluation = evaluate_model(
                result.model,
                features.validation,
                split.validation[spec.target_column],
                model_name=name,
                split="validation",
                positive_label=spec.positive_label,
            )
        except SmartPredictError as exc:
            failures[name] = str(exc)
            logger.error("Model '%s' failed: %s", name, exc)
            continue
        except Exception as exc:  # noqa: BLE001
            failures[name] = f"{type(exc).__name__}: {exc}"
            logger.exception("Unexpected failure while training model '%s'", name)
            continue

        training_results.append(result)
        train_results[name] = train_evaluation.result
        validation_results[name] = evaluation.result

    if not training_results:
        details = "; ".join(f"{name}: {message}" for name, message in failures.items())
        msg = f"No model was trained successfully. {details}".strip()
        raise ModelTrainingError(msg)

    comparison = compare_models(
        training_results,
        validation_results,
        primary_metric=config.evaluation.primary_metric,
        direction=config.evaluation.optimization_direction,
        failure_messages=failures,
    )
    best = select_best_model(comparison, training_results)
    logger.info(
        "Selected model '%s' by validation %s (%s)",
        best.name,
        comparison.primary_metric,
        comparison.optimization_direction,
    )

    # Persist validation-only evidence before the isolated test evaluation.
    validation_written = save_validation_reports(
        validation_results, config, validation_report_paths
    )

    # The isolated test set is touched only here, after model selection.
    final_test = evaluate_model(
        best.model,
        features.test,
        split.test[spec.target_column],
        model_name=best.name,
        split="test",
        positive_label=spec.positive_label,
        decision_threshold=effective_threshold,
    )
    logger.info("Final test evaluation completed once for '%s'", best.name)

    plots = generate_evaluation_plots(
        final_test,
        paths["confusion_matrix"].parent,
        confusion_file=paths["confusion_matrix"].name,
        roc_file=paths["roc_curve"].name,
        precision_recall_file=paths["precision_recall_curve"].name,
    )

    generalization = _generalization_report(
        train_results[best.name], validation_results[best.name]
    )
    calibration = (
        calibration_summary(final_test.y_true, final_test.y_prob)
        if final_test.y_prob is not None
        else None
    )

    selected_params = dict(config.models[best.name].params)
    metadata = build_model_metadata(
        config=config,
        spec=spec,
        dataset_fingerprint=load_metadata.sha256,
        selected_model=best.name,
        selected_params=selected_params,
        training_duration_seconds=float(best.metadata["duration_seconds"]),
        dataset_dimensions={
            "rows": load_metadata.n_rows,
            "columns": load_metadata.n_columns,
        },
        split_sizes=split.metadata.sizes,
        feature_names=features.feature_names,
        validation_metrics=dict(validation_results[best.name].metrics),
        test_result=final_test.result,
        decision_threshold=effective_threshold,
        generalization=generalization,
    )
    final_test_report = build_final_test_report(
        selected_model=best.name,
        decision_threshold=effective_threshold,
        test_result=final_test.result,
        primary_selection_metric=comparison.primary_metric,
        optimization_direction=comparison.optimization_direction,
        validation_result=validation_results[best.name],
        generalization=generalization,
        calibration=calibration,
        note=(
            "The model was selected using validation metrics only; the test "
            "split was evaluated exactly once after selection."
        ),
        policy_note=(
            "The final test split evaluates the already locked decision policy. "
            "No model or threshold decision was made from test labels."
        ),
    )

    written = save_model_bundle(
        model=best.model,
        preprocessor=preprocessor,
        metadata=metadata,
        comparison=comparison.to_dict(),
        final_test_report=final_test_report,
        paths=paths,
    )
    written.update(validation_written)
    written["validation_reports_dir"] = str(
        effective_reports_dir / "validation_reports"
    )
    written.update(plots)
    return TrainingWorkflowResult(
        spec=spec,
        config=config,
        load_metadata=load_metadata,
        validation_report=validation_report,
        split=split,
        features=features,
        training_results=tuple(training_results),
        train_results=train_results,
        validation_results=validation_results,
        comparison=comparison,
        final_test=final_test,
        artifact_paths=written,
    )
