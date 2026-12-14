# C10 Repository and Git Audit

## Git state

| Item | Value |
|---|---|
| Branch | `main` |
| HEAD | `8c959bdd8cbb07f5070f2c4789b0037abbc6dfc7` |
| Staged changes | None |
| Commits/pushes in C10 | None |
| Production artifact replacement | None |

The HEAD matches the documented production release commit. Recent history includes the API hardening, dashboard, and documentation commits.

## Existing modifications and untracked files (preserved, not touched)

Modified tracked files:

- `pyproject.toml` (user change)
- `requirements.txt` (user change)

Untracked files/directories:

- `.github/`
- `catboost_info/`
- `reports/c7/`, `reports/c8/`, `reports/c9/`
- `reports/deployment/final_render_release_report.md`, `reports/deployment/render_import_failure_audit.md`
- `reports/optimization/`, `reports/production_readiness/`
- `scripts/c6_experiments.py`, `scripts/c7_experiments.py`, `scripts/c8_validation.py`, `scripts/c9_optimization.py`
- `src/smartpredict/c6_features.py`, `c7_features.py`, `c8_statistics.py`, `c9_features.py`
- `tests/test_c6_features.py`, `test_c7_features.py`, `test_c8_statistics.py`, `test_c8_validation.py`, `test_c9_features.py`, `test_c9_optimization.py`

No reset, clean, stash, checkout, or restore was performed.

## Architecture

- `src/smartpredict/`: package with data validation/splitting, training-only preprocessing, model registry/training/prediction, validated bundle loading, FastAPI service, optimization, explainability, deployment healthcheck.
- `src/smartpredict/api/`: `app.py` factory, `dependencies.py` lazy bundle loading, `middleware.py` API-key and body-size guards, `routes/endpoints.py`, `schemas.py`, `errors.py`.
- `dashboard/`: Streamlit multipage app (`app.py`, 4 pages, components, typed HTTPX client, tests). It never loads model artifacts; all inference goes through the API.
- `deployment/bundle/`: byte-identical copy of the production model/report bundle used by the Docker image.
- `configs/data.yaml`, `configs/train.yaml`: dataset contract and training/artifact configuration.
- `Dockerfile`, `docker-compose.yml`: CPU runtime packaging and read-only artifact mounts.

## Production artifacts

- `artifacts/models/best_model.joblib`
- `artifacts/models/preprocessing_pipeline.joblib`
- `artifacts/models/model_metadata.json`
- `artifacts/reports/` (model comparison, final test report, split metadata, validation report)
- Deployment copy: `deployment/bundle/models/` + `deployment/bundle/reports/`

SHA-256 prefixes verified in C10: `92B3F6D6975A` (`best_model.joblib`) and `56166A0A2AC2` (`preprocessing_pipeline.joblib`), matching the historical reference values and the metadata integrity manifest. The deployment copy has identical hashes.

## Experimental candidate artifacts

- `artifacts/c7/candidate_bundle/` — C7 XGBoost, 74 features, threshold 0.37.
- `artifacts/c8/candidate_bundle/` — C6 XGBoost, 66 features, threshold 0.33.
- `artifacts/c9/candidate_bundle/` — C6 XGBoost, 66 features, threshold 0.33. Its model artifact is byte-identical to the C8 candidate (`228439F6D6BE`), so C8/C9 expose the same experimental candidate.

None of these is production. No candidate was copied into `artifacts/models/` or `deployment/bundle/`.

## Test and validation infrastructure

- pytest suite: core, data, features, models, API, deployment, optimization, explainability, dashboard, documentation, plus C6/C7/C8/C9 regression tests.
- Ruff configuration in `pyproject.toml`; Mypy configuration; GitHub Actions workflow `.github/workflows/ci.yml`.
- Production bundle loader (`load_validated_bundle`) enforces schema, runtime compatibility, integrity manifest, feature-name/count parity, and model/preprocessor contracts.
- API tests cover auth, request guards, public liveness, discovery, and response contracts.

## Known technical risks

1. Adaptive model-selection risk: the same development partition was reused across C5-C9, so development CV numbers are optimistic relative to nested CV.
2. Historical test partition was inspected in earlier phases; it is not a fresh holdout and cannot support independent generalization or promotion claims.
3. No independent external dataset is available.
4. Experimental candidate thresholds (0.33) were selected on development OOF predictions; no independent threshold policy validation exists.
5. The deployed Render configuration is not fully represented in the repository (no `render.yaml`); external authenticated endpoints were not verified.
6. No request-rate limiting is implemented; only body-size and batch-size limits.
7. Ruff reports 122 findings confined to pre-existing untracked C6/C8 experimental files (see `quality_validation_report.md`).
8. `.streamlit/secrets.toml` exists locally and is git-ignored; it must never be committed or printed.
