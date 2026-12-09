"""Lazy loading and injection of validated model artifacts for the API."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer

from smartpredict.config.schema import DatasetSpec
from smartpredict.config.settings import get_settings
from smartpredict.models.loader import load_validated_bundle


@dataclass(frozen=True)
class ModelArtifacts:
    """All saved objects required to serve predictions."""

    spec: DatasetSpec
    preprocessor: ColumnTransformer
    model: ClassifierMixin
    metadata: dict[str, Any]
    feature_names: tuple[str, ...]
    selected_model: str
    threshold: float = 0.5


@lru_cache(maxsize=4)
def _cached_artifacts(
    models_dir: str,
    reports_dir: str | None = None,
    configs_dir: str | None = None,
) -> ModelArtifacts:
    """Load and cache artifacts for one model/report/config directory tuple."""
    return load_model_artifacts(
        models_dir=Path(models_dir),
        reports_dir=Path(reports_dir) if reports_dir is not None else None,
        configs_dir=Path(configs_dir) if configs_dir is not None else None,
    )


def load_model_artifacts(
    *,
    data_config: str | Path | None = None,
    train_config: str | Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    configs_dir: Path | None = None,
) -> ModelArtifacts:
    """Load the API-facing view of a centrally validated model bundle."""
    bundle = load_validated_bundle(
        data_config=data_config,
        train_config=train_config,
        models_dir=models_dir,
        reports_dir=reports_dir,
        configs_dir=configs_dir,
    )
    return ModelArtifacts(
        spec=bundle.spec,
        preprocessor=bundle.preprocessor,
        model=bundle.model,
        metadata=bundle.metadata,
        feature_names=bundle.feature_names,
        selected_model=bundle.selected_model,
        threshold=bundle.threshold,
    )


def get_artifacts() -> ModelArtifacts:
    """FastAPI dependency returning the process-wide saved artifacts."""
    settings = get_settings()
    return _cached_artifacts(
        str(settings.models_dir),
        str(settings.reports_dir),
        str(settings.configs_dir),
    )
