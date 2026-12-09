"""Regression tests for explicit final-report re-scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from smartpredict.api.dependencies import load_model_artifacts
from smartpredict.core.exceptions import ArtifactError
from smartpredict.evaluation.final_report import refresh_final_test_report


def _refresh(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    fast_training_configs: dict[str, Path],
    **kwargs: Any,
) -> dict[str, Any]:
    """Re-score the synthetic bundle with its synthetic data configuration."""
    return refresh_final_test_report(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        models_dir=deployment_models_dir,
        reports_dir=deployment_reports_dir,
        **kwargs,
    )


def test_final_report_refresh_requires_explicit_overwrite(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    fast_training_configs: dict[str, Path],
) -> None:
    """A historical report is never silently replaced."""
    with pytest.raises(ArtifactError, match="overwrite"):
        _refresh(deployment_models_dir, deployment_reports_dir, fast_training_configs)


def test_final_report_refresh_uses_locked_threshold_and_restores_integrity(
    deployment_models_dir: Path,
    deployment_reports_dir: Path,
    fast_training_configs: dict[str, Path],
) -> None:
    """Re-scoring uses the saved validation threshold and leaves a loadable bundle."""
    report_path = deployment_reports_dir / "final_test_report.json"
    original = report_path.read_text(encoding="utf-8")

    report = _refresh(
        deployment_models_dir,
        deployment_reports_dir,
        fast_training_configs,
        overwrite=True,
    )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    metadata = json.loads(
        (deployment_models_dir / "model_metadata.json").read_text(encoding="utf-8")
    )

    assert report["decision_policy"]["decision_threshold"] == pytest.approx(0.46)
    assert payload["test"]["metrics"]
    policy = payload["decision_policy"]
    assert policy["threshold_changed_after_test_evaluation"] is False
    assert metadata["final_test"]["decision_threshold"] == pytest.approx(0.46)
    assert metadata["final_test_evaluation_policy"]["test_used_for_selection"] is False
    assert len(metadata["artifact_integrity"]["files"]) == 4
    assert (
        deployment_reports_dir / "final_test_report.previous.json"
    ).read_text(encoding="utf-8") == original

    artifacts = load_model_artifacts(
        models_dir=deployment_models_dir, reports_dir=deployment_reports_dir
    )
    assert artifacts.threshold == pytest.approx(0.46)
