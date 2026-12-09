"""Integration test covering the training -> saved bundle -> serving path.

This guards against regressions where training artifacts are produced but cannot
be loaded and served through the real FastAPI dependency boundary.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from smartpredict.api.app import create_app
from smartpredict.config.settings import Settings
from smartpredict.core.paths import CONFIGS_DIR
from smartpredict.models.pipeline import run_training_workflow


def test_trained_bundle_can_be_served_through_api(
    fast_training_configs: dict[str, Path],
) -> None:
    """A freshly trained synthetic bundle loads, serves health, and predicts."""
    result = run_training_workflow(
        data_config=fast_training_configs["data_config"],
        train_config=fast_training_configs["train_config"],
        models_dir=fast_training_configs["models_dir"],
        reports_dir=fast_training_configs["reports_dir"],
        plots_dir=fast_training_configs["plots_dir"],
        overwrite=True,
    )

    settings = Settings(
        _env_file=None,
        configs_dir=CONFIGS_DIR,
        models_dir_override=fast_training_configs["models_dir"],
        reports_dir_override=fast_training_configs["reports_dir"],
        artifacts_dir=fast_training_configs["models_dir"].parent,
        allow_unauthenticated=True,
    )

    record = json.loads(
        result.split.validation.head(1)[list(result.spec.expected_columns)]
        .drop(columns=[result.spec.target_column], errors="ignore")
        .to_json(orient="records")
    )[0]

    app = create_app(settings=settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        health_payload = health.json()
        assert health_payload["status"] == "ok"
        assert health_payload["artifacts_ready"] is True

        prediction = client.post("/api/v1/predict", json=record)
        assert prediction.status_code == 200
        payload = prediction.json()
        assert payload["n_records"] == 1
        assert len(payload["labels"]) == 1
        assert 0.0 <= payload["probabilities"][0] <= 1.0
