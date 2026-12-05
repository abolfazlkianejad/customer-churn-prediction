# Cloud Deployment Preparation — Render Free + Streamlit Community Cloud

**Date:** 2026-12-05
**Scope:** preparation only. No Render Free service, Streamlit Community Cloud app, remote repo, remote health check, remote secret, remote CI, production deployment, or production readiness is claimed. No commit/push/history rewrite/destructive operation. No model retraining, hyperparameter/threshold change, reported-metric change, artifact regeneration, or artifact modification. No secret or customer value printed. No `.streamlit/secrets.toml` read into output or changed.

## 1. Repository inspection

Read current Git status / branch `main`, `.gitignore`, `.dockerignore`, `configs/data.yaml`, `configs/train.yaml`, `src/smartpredict/models/artifacts.py`, `src/smartpredict/models/loader.py`, `src/smartpredict/models/contract.py`, `src/smartpredict/api/dependencies.py`, `src/smartpredict/config/settings.py`, `src/smartpredict/cli/serve.py`, `src/smartpredict/deployment/healthcheck.py`, `dashboard/requirements.txt`, `dashboard/api_client.py`, `dashboard/config.py`, `dashboard/app.py`, pages, `pyproject.toml`, `requirements-runtime.txt`, README. Preserved all pre-existing user changes. No generated artifact removal. No secret scanner output with values.

### Required files from validated loader

`load_validated_bundle` uses `load_training_config`, `build_artifact_paths`, `BUNDLE_FILE_LABELS`, `validate_metadata_schema`, `validate_runtime_compatibility`, `verify_bundle_integrity`, `joblib.load`, `get_feature_names_out`, `validate_loaded_objects`, `read_decision_threshold`. `configs/train.yaml` `artifacts.directory=artifacts/models`, `artifacts.reports_directory=artifacts/reports`, `artifacts.bundle_files`:

- `model=best_model.joblib`
- `preprocessor=preprocessing_pipeline.joblib`
- `metadata=model_metadata.json`
- `comparison=model_comparison.json`
- `final_test=final_test_report.json`

`build_artifact_paths` uses **models_dir for model/preprocessor/metadata; reports_dir for comparison/final_test**. `CHECKSUMMED_LABELS=best_model,preprocessor,comparison,final_test`. Metadata required sections `schema_version`, `model`, `features`, `software_versions`, `runtime_contract`, `artifact_integrity`, `decision_threshold`; supported schema `1.0/2.0`, bundle `2.0`, critical packages `numpy,pandas,scikit-learn,joblib,xgboost`, Python3.13. No other loader inputs. `confusion_matrix`, `roc_curve`, `precision_recall_curve` are output paths not `BUNDLE_FILE_LABELS`. No `.pre_contract`, `.gitkeep`, `artifacts/optimization`, raw `data`, plots required. No `data` read at inference. `SMARTPREDICT_CONFIGS_DIR=configs` `data.yaml`+`train.yaml` required. No separate `dashboard` artifacts.

## 2. Minimal deployment artifact bundle

Created directories and copied existing files **unmodified** `shutil.copy2`, no retraining/regeneration. Source→destination `filecmp.cmp(shallow=False)` true and SHA-256 destination equals source. No source modified. No file content/customer output. Five exact files:

```text
deployment/bundle/models/best_model.joblib                                  source artifacts/models/best_model.joblib
deployment/bundle/models/preprocessing_pipeline.joblib                      source artifacts/models/preprocessing_pipeline.joblib
deployment/bundle/models/model_metadata.json                                source artifacts/models/model_metadata.json
deployment/bundle/reports/model_comparison.json                             source artifacts/reports/model_comparison.json
deployment/bundle/reports/final_test_report.json                            source artifacts/reports/final_test_report.json
```

Source comparison/final-test are **not** `artifacts/models`. No `model_metadata.json.pre_contract.json`, `artifacts/models/.gitkeep`, `artifacts/reports/*`, raw datasets, SQLite, `optuna_study.db`, `artifacts/optimization`, plots, `artifacts/explainability`, training caches, logs, secrets, unnecessary duplicates. No `deployment/bundle/models/model_comparison.json`. No `deployment/bundle/reports/model_metadata.json`. No `.joblib` regeneration. No `model_metadata` edit. **Model/preprocessing artifacts retain original hashes**. Integrity != authenticity; production requires trusted source/read-only mount/provenance review. `.gitignore artifacts/` applies original `artifacts`, not these `deployment` files; no Git action. `.dockerignore artifacts` no claim cloud packaging; no Docker task.

### Observed SHA-256 (safe integrity evidence)

| File | SHA-256 |
|---|---|
| `deployment/bundle/models/best_model.joblib` | `92b3f6d6975a1582226a3de16c0c29d1fff92bd11035d9f54a61b638474000c2` |
| `deployment/bundle/models/preprocessing_pipeline.joblib` | `56166a0a2ac2b0131872af697a91a8428cbb0803e4ce7734b1c7a08acdea448f` |
| `deployment/bundle/models/model_metadata.json` | `0b50e373bf09db0850df36d9333692820fda345f0b6a7724f89baa60fba9ddbf` |
| `deployment/bundle/reports/model_comparison.json` | `d54e4cbe509f0f1ab11fa7572240cc15d4396589d9a479b180d399e7d8673e55` |
| `deployment/bundle/reports/final_test_report.json` | `dd00b7b7db7a8443cea092951e2bdc6a3f88bd808b7a68e99c25d280e67506c6` |

## 3. Artifact validation actual commands / results

```powershell
$env:SMARTPREDICT_MODELS_DIR='deployment/bundle/models'
$env:SMARTPREDICT_REPORTS_DIR='deployment/bundle/reports'
$env:SMARTPREDICT_CONFIGS_DIR='configs'
```

Python validation used `load_training_config`, `json.loads`, `build_artifact_paths`, `BUNDLE_FILE_LABELS`, `validate_metadata_schema`, `validate_runtime_compatibility`, `verify_bundle_integrity`, `load_validated_bundle`. No printing artifact raw contents/customer. Results exit0:

```text
metadata_schema=PASS
sha256_integrity=PASS
python_dependency_compatibility=PASS
model_loading=PASS
preprocessor_loading=PASS
feature_count=45
threshold=0.46
selected_model=xgboost
```

Critical packages exact recorded runtime, Python `3.13.4` / `python_major_minor=3.13`. Original saved model `XGBoost`, no fit. No changed `model_metadata`. `read_decision_threshold=.46`. **No fresh external evaluation, no artifact authenticity proof.** Copied integrity relies original metadata checksums + trusted unmodified copy; no production signing.

### Real inference smoke test

```powershell
python -B scripts/inference_smoke.py --records data/processed/test.csv --limit 1
```

With exact env above, exit0. Existing valid first test record, no customer printed, `Churn` ignored for inference, no model artifact output. Actual output counts (not a changed metric):

```text
Validation finished: 0 error(s), 0 warning(s), 1 row(s) preserved
records=1 features=45
labels=[0]
probabilities=[0.34313]
identifier_used_as_feature=false
```

No customer ID, source record, secret, output artifact printed. Smoke output probability isn't new evaluation metric or reported test metric. **Original reported evaluation metrics untouched.** `threshold=.46`. No test record training. No test set tuning. No screenshots.

## 4. Dashboard dependencies

Inspected `dashboard/app.py`, `dashboard/pages/*`, `dashboard/components/*`, `dashboard/*.py`, no `joblib`, `xgboost`, `scikit-learn`, `smartpredict.models`, `predict_from_raw`, `load_validated_bundle`, artifact path usage. Actual external imports `streamlit`, `httpx`, `pandas`, `dashboard.*`, stdlib; no `numpy` direct. `dashboard.api_client` imports `httpx`. `dashboard.requirements.txt` separate lightweight:

```text
streamlit>=1.40,<2.0
httpx==0.28.1
pandas>=2.2,<3.0
pytest>=8.0
```

**HTTPX changed `httpx>=0.27,<1.0` → `httpx==0.28.1`.** Reused `requirements-dev.txt httpx==0.28.1` and currently installed `0.28.1`. No `smartpredict`, `joblib`, `xgboost`, `scikit-learn`, `optuna`, `shap`, `fastapi`, `uvicorn`, `matplotlib`, `seaborn`, ML training stack added. `pytest` retained test-only existing; no unnecessary dependency added. Streamlit itself transitive dependencies installed by platform. No `dashboard/requirements.txt` backend artifact. No `PYTHONPATH` artifact needed. `dashboard` imports `dashboard`, no `smartpredict`. No `SMARTPREDICT_*` model settings dashboard. No `frontend JS` key. **No complete ML training stack.**

## 5. Deployment compatibility actual source + smoke evidence

### Backend

- `pyproject.requires-python=">=3.13"`, classifier `3.13`, `mypy.python_version=3.13`, local **3.13.4**, artifact `python_major_minor=3.13`; `requirements-runtime` exact pins. **Python3.13 supported.** `PYTHON_VERSION=3.13.4` docs. No claim `3.13.18` local.
- pinned `requirements-runtime.txt`; `fastapi==0.165.0`, `uvicorn==0.54.0`, `xgboost==3.1.2`, `scikit-learn==1.9.1`, `numpy==2.3.5`, `pandas==2.3.0`, `joblib==1.5.3`, `PyYAML==6.0.3`, `pydantic==2.13.3`; no Optuna/SHAP/development extras. `pip install . --no-deps`. No package downgrade or model change.
- `create_app`, Uvicorn `python -m smartpredict.cli.serve`; `SMARTPREDICT_API_HOST=0.0.0.0`, CLI `--host 0.0.0.0`, `SMARTPREDICT_API_HOST`; no hardcoded `127.0.0.1` backend. **Platform `PORT`** supported through `--port ${PORT:-10000}`; actual local `PORT=18100`. No `PORT` automatic `SMARTPREDICT_API_PORT`, explicit command used. No `--reload`.
- `SMARTPREDICT_API_PREFIX=/api/v1`, `X-API-Key`, `SMARTPREDICT_API_KEY_HEADER=X-API-Key`, `SMARTPREDICT_API_KEY`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, `SMARTPREDICT_ENVIRONMENT=production`. Production rejects no key + unauthenticated. No auth weakening. No secret output. `SMARTPREDICT_MODELS_DIR=deployment/bundle/models`, `SMARTPREDICT_REPORTS_DIR=deployment/bundle/reports`, `SMARTPREDICT_CONFIGS_DIR=configs`. Working dir repo root. `SMARTPREDICT_ARTIFACTS_DIR` optional not needed. No raw data. No file upload model path.
- **Actual backend startup:** production + secure auth + bundle env + `PORT=18100`, `0.0.0.0`, no key `401`, wrong synthetic key `401`, correct synthetic `X-API-Key` `200`, `GET /api/v1/health`, startup model/preprocessor success. Stopped only created process. `PORT=18100`, `host=0.0.0.0`. No remote `Render` runtime verified.
- `GET /api/v1/health`, not `/predict` health, no `/status` readiness. Health app `python -m smartpredict.deployment.healthcheck`, `X-API-Key`, `SMARTPREDICT_HEALTHCHECK_URL`, optional `SMARTPREDICT_HEALTHCHECK_TIMEOUT_SECONDS`, `artifacts_ready`. No key printed.

### Streamlit

- `dashboard/app.py`, `dashboard/requirements.txt`, Python3.13.4, `streamlit.run`, server `X-API-Key`, `SMARTPREDICT_API_BASE_URL=http://127.0.0.1:18100` local test, `SMARTPREDICT_API_PREFIX=/api/v1`, `X-API-Key`, timeouts; no key in browser. No `SMARTPREDICT_ALLOW_UNAUTHENTICATED` dashboard bypass. `verify_tls=true`, no redirect. No `PYTHONPATH` key. No `SMARTPREDICT_MODELS_DIR`.
- `dashboard.config.load_api_config`, `load_api_prefix`, `st.secrets`, server env, secure `SMARTPREDICT_API_KEY`; not URL/page. No key `repr`. `SmartPredictApiClient`. No direct artifact. No `joblib`. No independent inference/preprocessing. **Dashboard exclusively FastAPI.**
- actual `dashboard_import=PASS`, `dashboard_model_artifact_loading=not_used`, actual `streamlit run` `streamlit_http=200`, synthetic server-side key outside repo. `dashboard tests 32 passed`. No remote Streamlit Community Cloud run. No `Streamlit` Docker claim. No no-secret browser output proof remote.
- no separate `.streamlit/secrets.toml` key in docs, no real local key copied, no `.streamlit/secrets.toml.example` production use.

## 6. README cloud section

Updated `README.md` with `Render Free + Streamlit Community Cloud preparation`, no `production-ready`. Includes required bundle, no forbidden artifacts/secrets, Python3.13.4, `X-API-Key`, production secure env, `PORT`, host0.0.0.0, build/start, `SMARTPREDICT_MODELS_DIR`, `SMARTPREDICT_REPORTS_DIR`, `SMARTPREDICT_CONFIGS_DIR`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, `SMARTPREDICT_ENVIRONMENT=production`, optional logs/limits, dashboard `main=dashboard/app.py`, requirements, `streamlit`, `httpx==0.28.1`, `pandas`, no ML, `X-API-Key`, `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_PREFIX`, `SMARTPREDICT_API_KEY`, `SMARTPREDICT_API_KEY_HEADER`, `SMARTPREDICT_CONNECT_TIMEOUT`, `SMARTPREDICT_READ_TIMEOUT`, health `GET /api/v1/health`, readiness `artifacts_ready/model_loaded/preprocessor_loaded/status`, no `/status` readiness, no key query, no unauthenticated health. No real `SMARTPREDICT_API_KEY`, no `onrender` actual account. No `render.yaml` added unnecessarily. No `license` change.

### Render Free manual commands

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-runtime.txt
python -m pip install . --no-deps
python -m smartpredict.cli.serve --host 0.0.0.0 --port ${PORT:-10000}
```

Build no `requirements-dev`, no `dashboard`, no `data`, no artifacts generated. `PYTHON_VERSION=3.13.4`. `PORT` `${PORT:-10000}`. `SMARTPREDICT_API_PORT` explicit not needed. No `SMARTPREDICT_API_HOST=127.0.0.1`. `PORT` no key. Render `restart` not relevant. No claim `Render Free` always sleeps/memory etc.

### Streamlit secrets manual

```toml
SMARTPREDICT_API_BASE_URL = "https://YOUR-RENDER-SERVICE.onrender.com"
SMARTPREDICT_API_PREFIX = "/api/v1"
SMARTPREDICT_API_KEY = "<same-unique-key-as-Render>"
SMARTPREDICT_API_KEY_HEADER = "X-API-Key"
SMARTPREDICT_CONNECT_TIMEOUT = 5.0
SMARTPREDICT_READ_TIMEOUT = 30.0
```

No trailing `/api/v1`, no actual key, no `.streamlit/secrets.toml` committed. `X-API-Key`. No `SMARTPREDICT_ALLOW_UNAUTHENTICATED`. No `SMARTPREDICT_MODELS_DIR`. No key screenshots. No production ready.

### Authenticated health manual

```bash
curl -H "X-API-Key: $SMARTPREDICT_API_KEY" \
  https://YOUR-RENDER-SERVICE.onrender.com/api/v1/health
```

This shell example reads environment but shell history/output concerns remain; no actual key recorded. No key in URL. `GET /api/v1/health`. No `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true`. `GET /api/v1/status` not readiness. **Platform health checks that cannot attach `X-API-Key` cannot call `/api/v1/health`; no auth weakening. Use separate liveness `/api/v1/status` only if intentionally acceptable and authenticated readiness separately.** No remote `Render` header support claimed. No actual `Render healthCheckPath` verified. Internal app health sends key. No `SMARTPREDICT_HEALTHCHECK_URL` key query.

## 7. Files created / modified this task

Created:

- `deployment/bundle/models/best_model.joblib` (byte-identical copy)
- `deployment/bundle/models/preprocessing_pipeline.joblib` (byte-identical)
- `deployment/bundle/models/model_metadata.json` (byte-identical)
- `deployment/bundle/reports/model_comparison.json` (byte-identical)
- `deployment/bundle/reports/final_test_report.json` (byte-identical)
- `reports/deployment/cloud_deployment_preparation.md`

Modified:

- `dashboard/requirements.txt` HTTPX `>=0.27,<1.0` → `==0.28.1`
- `README.md` cloud preparation + documentation links only
- no source model/preprocessor code, no `configs/data.yaml`, `configs/train.yaml`, `src`, `tests`, `requirements-runtime`, `.gitignore`, `.dockerignore`, no model artifacts source, no metrics. Previous uncommitted work retained. No `.env`, `.streamlit` source, no real credentials. No `deployment` extra reports/logs/caches intentionally added beyond bundle + this report. Temporary synthetic smoke secrets/logs outside repository. No artifacts downloaded.

## 8. Testing actual results

Artifact `python -B` commands exit0; inference smoke exit0; imports/startup exit0; statuses as above.

### Backend tests

Actual final results; no warning suppression:

- `python -B -m pytest -q`: exit **0**, **299 passed, 5 warnings**.
- `python -B -m pytest dashboard/tests -q`: exit **0**, **32 passed, 1 warning**.
- `python -B -m pytest tests/test_documentation.py -q`: exit **0**, **3 passed, 1 warning**.
- `python -B -m ruff check --no-cache .`: exit **0**, **All checks passed!**
- `python -B -m mypy --config-file pyproject.toml`: exit **0**, **no issues in 82 source files**.

The known `PytestRemovedIn10Warning` (`CallSpec2` → `CallSpec`, pytest10), `StarletteDeprecationWarning` (`httpx2`), Optuna `ExperimentalWarning`/`UserWarning`, and `use_container_width` warnings remain; no filters or `noqa` added. An intermediate docs scan had `297 passed + 2 documentation link failures` due not-yet-created links; those links were corrected and final reruns passed. No test changed. No `production-ready`.

### Exact final commands to rerun

```powershell
python -B -m pytest -q
python -B -m pytest dashboard/tests -q
python -B -m ruff check --no-cache .
python -B -m mypy --config-file pyproject.toml
python -B -m pytest tests\test_documentation.py -q
```

No `python -B -m pytest tests/test_deployment` only requirement; full core includes it. No Docker commands required for cloud prep. No `git` operations. No remote CI. No package rebuild in this narrower task. No `--suppress` warning. `SMARTPREDICT_API_KEY` not printed.

## 9. Remaining blockers / manual actions

- **No actual Render Free deployment**: manually provide repo access/cloud account, Python3.13.4, build/start, secure unique `SMARTPREDICT_API_KEY` via Render secrets, artifact bundle, read-only source, `PORT`, production `X-API-Key`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, test health with key, verify cold start/free-tier limits. No `X-API-Key` value included. No real secret rotation claimed. No remote CI. No production ready.
- **No actual Streamlit Community Cloud deployment**: connect repository, `dashboard/app.py`, `dashboard/requirements.txt`, Python3.13.4, set server-side secrets `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_PREFIX`, `SMARTPREDICT_API_KEY`, `SMARTPREDICT_API_KEY_HEADER`, timeouts; match Render key, `X-API-Key`, no artifacts, test actual remote backend TLS, no key output, no remote app claim. `SMARTPREDICT_API_BASE_URL` `YOUR...` placeholder only.
- **Render health-check auth**: if platform cannot attach `X-API-Key`, `/api/v1/health` returns401; don't disable auth; use separate liveness `/api/v1/status` if allowed + external readiness `/api/v1/health`. No actual remote `healthCheckPath` verification.
- **Artifact trust**: verify source, read-only, no untrusted joblib; external signing/provenance if production; no artifact signature claim.
- **Render no commit/push authorization**: no Git changes committed/pushed; user must separately authorize remote.
- no remote penetration test, remote CI, monitoring/drift/fairness/production validation. No `production ready`. No external API key provided. No `Render Free` `SMARTPREDICT_API_KEY` rotation automatic. No new license.
