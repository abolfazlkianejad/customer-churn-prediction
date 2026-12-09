"""Tests proving every persisted-artifact entry point shares one validator."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from smartpredict.api.dependencies import load_model_artifacts
from smartpredict.config.loader import load_dataset_spec, load_training_config
from smartpredict.core.exceptions import (
    ArtifactError,
    ExplainabilityError,
    OptimizationError,
)
from smartpredict.core.paths import PROJECT_ROOT
from smartpredict.explainability.service import load_explanation_inputs
from smartpredict.models import loader as loader_module
from smartpredict.models.loader import load_validated_bundle
from smartpredict.optimization.pipeline import load_optimization_inputs


def _break_runtime(metadata_path: Path) -> None:
    """Make the saved bundle incompatible without changing its checksums."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["runtime_contract"]["critical_versions"]["numpy"] = "0.0.0"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")


def _forbid_deserialization(calls: list[str]) -> Any:
    """Return a loader replacement that records any deserialization attempt."""

    def forbidden(*_: Any, **__: Any) -> None:
        """Fail if any entry point reaches joblib.load."""
        calls.append("joblib.load")
        msg = "Incompatible pickle was deserialized."
        raise AssertionError(msg)

    return forbidden


def test_api_loader_fails_before_deserialization(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The API path rejects a bad runtime before unpickling."""
    _break_runtime(deployment_models_dir / "model_metadata.json")
    calls: list[str] = []
    monkeypatch.setattr(
        loader_module.joblib, "load", _forbid_deserialization(calls)
    )

    with pytest.raises(ArtifactError, match="compatibility check failed"):
        load_model_artifacts(
            models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
        )

    assert calls == []


def test_central_loader_fails_before_deserialization(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared boundary applies the same check to all consumers."""
    _break_runtime(deployment_models_dir / "model_metadata.json")
    calls: list[str] = []
    monkeypatch.setattr(
        loader_module.joblib, "load", _forbid_deserialization(calls)
    )

    with pytest.raises(ArtifactError, match="compatibility check failed"):
        load_validated_bundle(
            models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
        )

    assert calls == []


def test_explainability_loader_fails_before_deserialization(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SHAP input loading cannot deserialize an unverified bundle."""
    _break_runtime(deployment_models_dir / "model_metadata.json")
    calls: list[str] = []
    monkeypatch.setattr(
        loader_module.joblib, "load", _forbid_deserialization(calls)
    )

    with pytest.raises(ExplainabilityError, match="validated model artifacts"):
        load_explanation_inputs(
            models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
        )

    assert calls == []


def test_optimization_loader_fails_before_deserialization(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optimization cannot load an unverified baseline estimator."""
    _break_runtime(deployment_models_dir / "model_metadata.json")
    data_dir = tmp_path / "optimization-inputs"
    data_dir.mkdir(parents=True)
    (data_dir / "train.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (data_dir / "validation.csv").write_text("a,b\n3,4\n", encoding="utf-8")

    config = load_training_config()
    config = replace(
        config,
        optimization=replace(config.optimization, data_directory=data_dir),
        artifacts=replace(
            config.artifacts,
            models_dir=deployment_models_dir,
            reports_dir=deployment_reports_dir,
        ),
    )
    monkeypatch.setattr(
        loader_module, "load_training_config", lambda *_, **__: config
    )
    calls: list[str] = []
    monkeypatch.setattr(
        loader_module.joblib, "load", _forbid_deserialization(calls)
    )

    with pytest.raises(OptimizationError, match="valid saved baseline bundle"):
        load_optimization_inputs(config, load_dataset_spec())

    assert calls == []


def test_inference_smoke_uses_the_shared_validated_loader(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The smoke script delegates to the validator before any deserialization."""
    source = (PROJECT_ROOT / "scripts/inference_smoke.py").read_text(
        encoding="utf-8"
    )
    assert "joblib.load" not in source
    assert "load_validated_bundle" in source

    spec = importlib.util.spec_from_file_location(
        "smartpredict_smoke_test", PROJECT_ROOT / "scripts/inference_smoke.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    _break_runtime(deployment_models_dir / "model_metadata.json")
    calls: list[str] = []
    monkeypatch.setattr(
        loader_module.joblib, "load", _forbid_deserialization(calls)
    )
    monkeypatch.setattr(
        module,
        "load_validated_bundle",
        lambda: load_validated_bundle(
            models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
        ),
    )

    with pytest.raises(ArtifactError, match="compatibility check failed"):
        module.run_smoke(records=pd.DataFrame({"placeholder": [1]}))

    assert calls == []
