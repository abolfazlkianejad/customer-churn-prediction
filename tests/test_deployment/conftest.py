"""Synthetic fixtures for deployment-focused tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier

from smartpredict.api.dependencies import load_model_artifacts
from smartpredict.config.settings import Settings
from smartpredict.core.paths import CONFIGS_DIR, PROJECT_ROOT
from smartpredict.models.contract import (
    ARTIFACT_BUNDLE_SCHEMA_VERSION,
    ARTIFACT_METADATA_SCHEMA_VERSION,
    build_integrity_payload,
    build_runtime_contract,
)
from smartpredict.models.metadata import software_versions

# A deliberately internal-looking path verifies that the API response sanitizer
# removes filesystem details even when metadata contains them.
_SYNTHETIC_RAW_PATH = r"C:\Users\developer\Customer Churn\data\raw\synthetic.csv"


def write_bundle(
    models_dir: Path,
    preprocessor: ColumnTransformer,
    model: DummyClassifier,
    *,
    reports_dir: Path,
    feature_count: int | None = None,
    threshold: float = 0.46,
) -> Path:
    """Persist a synthetic, schema-compatible inference bundle."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    joblib.dump(model, models_dir / "best_model.joblib")
    joblib.dump(preprocessor, models_dir / "preprocessing_pipeline.joblib")
    metadata: dict[str, Any] = {
        "schema_version": ARTIFACT_METADATA_SCHEMA_VERSION,
        "artifact_bundle_schema_version": ARTIFACT_BUNDLE_SCHEMA_VERSION,
        "experiment": {"name": "synthetic-deployment-fixture", "seed": 42},
        "model": {"selected": "xgboost", "parameters": {}, "random_seed": 42},
        "dataset": {"name": "synthetic", "raw_path": _SYNTHETIC_RAW_PATH},
        "features": {
            "count": feature_count if feature_count is not None else len(feature_names),
            "names": feature_names,
        },
        "decision_threshold": {
            "schema_version": ARTIFACT_BUNDLE_SCHEMA_VERSION,
            "selected_threshold": threshold,
            "criterion": "synthetic_fixture",
        },
        "software_versions": software_versions(),
        "runtime_contract": build_runtime_contract(),
    }
    paths = {
        "best_model": models_dir / "best_model.joblib",
        "preprocessor": models_dir / "preprocessing_pipeline.joblib",
        "metadata": models_dir / "model_metadata.json",
        "comparison": reports_dir / "model_comparison.json",
        "final_test": reports_dir / "final_test_report.json",
    }
    paths["comparison"].write_text("{}", encoding="utf-8")
    paths["final_test"].write_text("{}", encoding="utf-8")
    metadata["artifact_integrity"] = build_integrity_payload(paths)
    paths["metadata"].write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return models_dir


@pytest.fixture()
def deployment_reports_dir(tmp_path: Path) -> Path:
    """Create an isolated report directory for the synthetic bundle."""
    return tmp_path / "artifacts" / "reports"


@pytest.fixture()
def deployment_models_dir(
    tmp_path: Path,
    prepared_training_data: dict[str, Any],
    deployment_reports_dir: Path,
) -> Path:
    """Create a model bundle from synthetic records only."""
    model = DummyClassifier(strategy="stratified", random_state=42)
    model.fit(
        prepared_training_data["features"].train,
        prepared_training_data["y_train"],
    )
    return write_bundle(
        tmp_path / "artifacts" / "models",
        prepared_training_data["preprocessor"],
        model,
        reports_dir=deployment_reports_dir,
    )


@pytest.fixture()
def deployment_settings(
    deployment_models_dir: Path, deployment_reports_dir: Path
) -> Settings:
    """Return settings that point at the synthetic model bundle."""
    return Settings(
        _env_file=None,
        models_dir_override=deployment_models_dir,
        reports_dir_override=deployment_reports_dir,
        configs_dir=CONFIGS_DIR,
        artifacts_dir=PROJECT_ROOT / "artifacts",
        allow_unauthenticated=True,
    )


@pytest.fixture()
def deployment_bundle(
    deployment_models_dir: Path, deployment_reports_dir: Path
) -> dict[str, Any]:
    """Load the synthetic bundle through the production loader."""
    artifacts = load_model_artifacts(
        models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
    )
    return {
        "artifacts": artifacts,
        "models_dir": deployment_models_dir,
        "reports_dir": deployment_reports_dir,
    }
