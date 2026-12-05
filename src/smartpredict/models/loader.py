"""Single validated boundary for loading persisted model artifacts.

Every entry point that deserializes a saved bundle calls this module. Schema,
runtime, presence, integrity, and metadata checks run before ``joblib.load``;
estimator/preprocessor interface checks necessarily run after deserialization.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer

from smartpredict.config.loader import load_dataset_spec, load_training_config
from smartpredict.config.schema import DatasetSpec, TrainingConfig
from smartpredict.core.exceptions import ArtifactError
from smartpredict.core.logging import get_logger
from smartpredict.models.artifacts import build_artifact_paths
from smartpredict.models.contract import (
    BUNDLE_FILE_LABELS,
    validate_metadata_schema,
    validate_runtime_compatibility,
    verify_bundle_integrity,
)
from smartpredict.models.metadata import read_decision_threshold

logger = get_logger(__name__)


@dataclass(frozen=True)
class ValidatedModelBundle:
    """All objects and paths verified before serving or analyzing a model."""

    spec: DatasetSpec
    config: TrainingConfig
    preprocessor: ColumnTransformer
    model: ClassifierMixin
    metadata: dict[str, Any]
    feature_names: tuple[str, ...]
    selected_model: str
    threshold: float
    paths: dict[str, Path]


def validate_loaded_objects(
    metadata: Mapping[str, Any],
    feature_names: tuple[str, ...],
    model: ClassifierMixin,
    preprocessor: ColumnTransformer,
) -> str:
    """Verify that deserialized objects satisfy the saved metadata contract.

    Args:
        metadata: Deserialized model metadata.
        feature_names: Feature names produced by the saved preprocessor.
        model: Saved estimator.
        preprocessor: Saved transformer.

    Returns:
        The selected model name from metadata.

    Raises:
        ArtifactError: If the bundle contract is incomplete or inconsistent.

    """
    validate_metadata_schema(metadata)
    model_section = metadata.get("model")
    if not isinstance(model_section, Mapping):
        msg = "Saved metadata is missing the 'model' section."
        raise ArtifactError(msg)
    selected_model = model_section.get("selected")
    if not isinstance(selected_model, str) or not selected_model.strip():
        msg = "Saved metadata is missing a valid selected model name."
        raise ArtifactError(msg)

    features_section = metadata.get("features")
    if not isinstance(features_section, Mapping):
        msg = "Saved metadata is missing the 'features' contract."
        raise ArtifactError(msg)

    saved_names = features_section.get("names")
    saved_count = features_section.get("count")
    if not isinstance(saved_names, list) or not all(
        isinstance(name, str) for name in saved_names
    ):
        msg = "Saved metadata feature names must be a list of strings."
        raise ArtifactError(msg)
    if isinstance(saved_count, bool) or not isinstance(saved_count, int):
        msg = "Saved metadata feature count must be an integer."
        raise ArtifactError(msg)
    if saved_count != len(feature_names) or tuple(saved_names) != feature_names:
        msg = "Saved feature metadata does not match the preprocessing pipeline."
        raise ArtifactError(msg)

    if not callable(getattr(preprocessor, "transform", None)) or not callable(
        getattr(preprocessor, "get_feature_names_out", None)
    ):
        msg = "Saved preprocessing artifact is missing the transform contract."
        raise ArtifactError(msg)
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        msg = "Saved model artifact is missing the prediction contract."
        raise ArtifactError(msg)

    model_count = getattr(model, "n_features_in_", None)
    if model_count is not None:
        try:
            normalized_count = int(model_count)
        except (TypeError, ValueError) as exc:
            msg = "Saved model reports an invalid feature count."
            raise ArtifactError(msg) from exc
        if normalized_count != len(feature_names):
            msg = "Saved model feature count does not match preprocessing output."
            raise ArtifactError(msg)

    return selected_model


def load_validated_bundle(
    *,
    data_config: str | Path | None = None,
    train_config: str | Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    configs_dir: Path | None = None,
) -> ValidatedModelBundle:
    """Load one model bundle after every pre-deserialization check succeeds.

    Args:
        data_config: Optional dataset configuration override.
        train_config: Optional training configuration override.
        models_dir: Optional model directory override.
        reports_dir: Optional report directory override.
        configs_dir: Optional directory containing the default YAML files.

    Returns:
        The validated model bundle.

    Raises:
        ArtifactError: If any required file, contract, or object check fails.

    """
    spec = load_dataset_spec(data_config, configs_dir=configs_dir)
    config = load_training_config(
        data_config, train_config, configs_dir=configs_dir
    )
    paths = build_artifact_paths(
        config.artifacts, models_dir=models_dir, reports_dir=reports_dir
    )
    missing = [label for label in BUNDLE_FILE_LABELS if not paths[label].is_file()]
    if missing:
        msg = "Incomplete model bundle; missing components: " + ", ".join(missing)
        raise ArtifactError(msg)

    try:
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.error("Metadata load failed: %s: %s", type(exc).__name__, exc)
        msg = "Saved model metadata could not be read or parsed."
        raise ArtifactError(msg) from exc
    if not isinstance(metadata, dict):
        msg = "Saved model_metadata.json must contain a JSON object."
        raise ArtifactError(msg)

    validate_metadata_schema(metadata)
    validate_runtime_compatibility(metadata)
    verify_bundle_integrity(paths, metadata)

    try:
        model = joblib.load(paths["best_model"])
        preprocessor = joblib.load(paths["preprocessor"])
        feature_names = tuple(
            str(name) for name in preprocessor.get_feature_names_out()
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Artifact deserialization failed: %s: %s", type(exc).__name__, exc)
        msg = (
            f"Could not load saved artifacts ({type(exc).__name__}). "
            "Verify that the model bundle is complete and compatible."
        )
        raise ArtifactError(msg) from exc

    selected_model = validate_loaded_objects(
        metadata, feature_names, model, preprocessor
    )
    return ValidatedModelBundle(
        spec=spec,
        config=config,
        preprocessor=preprocessor,
        model=model,
        metadata=metadata,
        feature_names=feature_names,
        selected_model=selected_model,
        threshold=read_decision_threshold(metadata),
        paths=paths,
    )
