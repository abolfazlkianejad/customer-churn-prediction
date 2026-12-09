"""Regression tests for fail-before-deserialization in the API loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from smartpredict.api.dependencies import load_model_artifacts
from smartpredict.core.exceptions import ArtifactError


def test_loader_rejects_incompatible_bundle_before_joblib_load(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The API never unpickles a bundle with a known runtime mismatch."""
    metadata_path = deployment_models_dir / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["runtime_contract"]["critical_versions"]["numpy"] = "0.0.0"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    calls: list[str] = []

    def forbidden_load(*_: Any) -> None:
        """Record and reject any attempt to deserialize the bundle."""
        calls.append("joblib.load")
        msg = "Incompatible pickle was deserialized."
        raise AssertionError(msg)

    monkeypatch.setattr("smartpredict.models.loader.joblib.load", forbidden_load)

    with pytest.raises(ArtifactError, match="compatibility check failed"):
        load_model_artifacts(
            models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
        )
    assert calls == []
