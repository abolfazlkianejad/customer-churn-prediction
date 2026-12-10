# Architecture

SmartPredict is a modular `src`-layout Python package with separate model, API, and dashboard responsibilities. No component invented in documentation exists in source.

## End-to-end flow

```mermaid
flowchart TB
    subgraph Data[Data and model development]
        Input[Data Input<br/>IBM Telco CSV] --> Validation[Data Validation<br/>schema / ranges / categories / IDs]
        Validation --> Split[Deterministic stratified split<br/>70% train / 15% validation / 15% test<br/>seed 42]
        Split --> Preprocessing[Training-only preprocessing<br/>fit train / transform all splits]
        Preprocessing --> Training[Model Training<br/>four candidates / no test selection]
        Training --> Evaluation[Model Evaluation<br/>ROC-AUC selection / validation threshold<br/>locked final test report]
        Training -. optional .-> Optuna[Optuna<br/>train CV + validation only<br/>not promoted automatically]
        Training -. optional .-> SHAP[SHAP explainability<br/>saved model + validation<br/>not causal]
        Evaluation --> Artifacts[Model Artifacts<br/>XGBoost / preprocessor / metadata<br/>integrity checked / read-only serving]
    end

    subgraph Serving[Inference serving]
        Artifacts --> Core[SmartPredict Core<br/>predict_from_raw<br/>saved preprocessor + model + threshold]
        API[FastAPI<br/>X-API-Key /api/v1<br/>strict request guards + safe errors] --> Core
        Artifacts -. trusted read-only mount .-> API
    end

    subgraph Presentation[Presentation]
        Browser[Browser user<br/>no credentials exposed] --> Streamlit[Streamlit Server<br/>server-side secrets]
        Streamlit -->|HTTPX Client<br/>X-API-Key JSON| API
        Streamlit -. never loads artifacts .-> Browser
    end
```

`Data Input → Data Validation → Preprocessing → Model Training → Model Evaluation → Model Artifacts → FastAPI → Streamlit Dashboard` describes development/serving. FastAPI calls SmartPredict Core; Streamlit does not call Core directly and does not read model artifacts.

## Source layout

```text
src/smartpredict/
├── core/             exceptions, logging, paths, seed
├── config/           typed YAML + environment settings, secure path checks
├── data/             CSV loading, schema, validation, splitting, pipeline
├── features/         raw preparation + ColumnTransformer construction
├── models/           training, prediction, metadata, contract, secure loader, artifacts
├── evaluation/       metrics, comparison, plots, final reports
├── optimization/     Optuna study, CV, threshold, artifacts, resource cleanup
├── explainability/   SHAP service
├── api/              create_app, schemas, guards, dependencies, safe errors, routes
├── deployment/       dependency-free authenticated container health probe
└── cli/              prepare_data, train, optimize, explain, serve

dashboard/
├── app.py            navigation / shared reusable HTTPX client
├── pages/            Overview / Customer Prediction / Batch Prediction / Model Information
├── api_client.py     typed HTTPX client, server-side key, safe errors, lifecycle
├── batch.py          strict CSV validation, atomic chunks, alignment, safe output CSV
├── processing.py     sequential processing / failure retention
├── config.py         server-side secrets / environment; verify TLS
├── components/       forms, charts, metrics
└── tests/            dashboard unit tests

artifacts/models/     local best_model.joblib / preprocessing_pipeline.joblib / model_metadata.json
artifacts/reports/    local validation, comparison, final-test evidence
artifacts/...         local plots / explainability / optimization; not source code
configs/              data and training contracts
tests/                core API/ML/security/deployment/docs tests
```

## Data contract and preprocessing

- `configs/data.yaml`: raw source, `customerID`, `Churn=Yes/No`, 19 model fields + identifier + optional target, numeric/categorical types, allowed values/ranges, strict validation.
- 7,043 supplied rows; 20 raw inference fields excluding optional `Churn`; `customerID` required by current schema but not model input; `Churn` optional at inference.
- **45 transformed features**, order checked against saved preprocessor. No target-derived feature. No fit at inference. `handle_unknown=ignore` does not override strict raw unknown-category validation. No silent row removal.
- numeric median imputation + `StandardScaler`; categorical most-frequent imputation + one-hot; supplied 11 `TotalCharges` blanks emitted as `BLANK_NUMERIC`; fitted train-only.
- split before fit; seed 42; no pairwise split overlap; no duplicate customer IDs in supplied data; no group-temporal split claim.
- `load_validated_bundle` validates artifact schema/version, selected model, preprocessor/model feature names/count/classes, metadata, integrity, threshold, runtime versions, safe paths; `predict_from_raw` reuses saved preprocessor. No dashboard preprocessing.
- **Integrity != authenticity.** Artifacts require trusted source/read-only deployment and external provenance/signing for production; no signing claim.

## Model and evaluation

Locked `xgboost`, `XGBClassifier`, objective `binary:logistic`, `eval_metric=logloss`, `tree_method=hist`, 200 estimators, depth4, learning rate `.05`, `subsample=.8`, `colsample_bytree=.8`, `min_child_weight=3`, `reg_lambda=1`, seed42. Exact pinned inference versions in `requirements-runtime.txt` / metadata. No retraining or hyperparameter change for portfolio work. No model calibration layer.

Four validation candidates; `roc_auc` maximize; XGBoost selected; no test comparison; paired bootstrap no significant XGBoost advantage. Final test **n=1057** `[[687,89],[129,152]]`; `optimized_candidate_deployed=false`. `0.46` validation-only; label `probability >= .46`. See `docs/model_evaluation.md` and `reports/production_readiness/ml_evaluation_review.md`. No production/future-data claim.

## Optional model development

- `python -m smartpredict.cli.prepare_data`: validation/split outputs.
- `python -m smartpredict.cli.train`: train/compare/select + locked test scoring; explicit output dirs recommended; `--overwrite` explicit.
- `python -m smartpredict.cli.optimize`: Optuna pinned development dependency; train-CV + validation threshold; no test; explicit resume; no global optimum; no automatic promotion; Optuna resource cleanup in `try/finally`.
- `python -m smartpredict.cli.explain`: SHAP; no FastAPI SHAP route; no retraining.
- `scripts/inference_smoke.py`: saved-artifact smoke test.

These are separate optional workflows, not dashboard/runtime dependencies. Inference Docker intentionally excludes Optuna/SHAP development extras where not needed.

## API boundary

FastAPI `create_app`, `/api/v1` default, lifespan secure artifact warm-up, `RequestGuardsMiddleware`, `X-API-Key`, required key/production secure default, safe public model projection, strict `BatchPredictionRequest`, `PredictionResponse`, `HealthResponse`, `SchemaResponse`, `LimitsResponse`, `ModelInfoResponse`, `StatusResponse`. See `docs/api.md`.

- `POST /api/v1/predict`: one raw object.
- `POST /api/v1/predict/batch`: `records`, ordered output, no CSV API, no failed fabricated row, atomic limits.
- `GET /api/v1/health`: artifact readiness, **not `/status`**, key required.
- `GET /api/v1/status`: lightweight liveness only.
- `GET /api/v1/schema`, `/api/v1/limits`, `/api/v1/model/info`.
- no auth weakening, no raw path/secret error, no customer data logging requirement claimed, no external penetration test.

## Dashboard boundary

Streamlit server reads `.streamlit/secrets.toml` or server env; `SMARTPREDICT_API_KEY`, `SMARTPREDICT_API_KEY_HEADER`, `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_PREFIX`, timeouts; same key as FastAPI; key hidden from browser and errors. Reusable HTTPX `SmartPredictApiClient`, `X-API-Key`, timeouts, `verify_tls=True`, no redirects, close/context manager. Browser does not receive key. Backend API remains source of schema, health, limits, model info, labels/probability/threshold. See `docs/dashboard.md`.

Four actual pages; no SHAP dashboard; no extra model loading; no complete-success claim for partial chunks; no fabricated output. Safe CSV output.

## Deployment boundary

Optional `Dockerfile` CPU builder + runtime, pinned Python3.13 base, package wheel, minimal pinned runtime, no dev artifacts, non-root, no secret baking, `.dockerignore`, read-only model/report mounts, `X-API-Key`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, health probe `/api/v1/health`. Compose API service only. No Docker runtime verification in this environment. See `docs/docker.md`.

## Quality boundary

Pytest, API security, artifact contract, Optuna cleanup, dashboard, docs; Ruff/Mypy/compileall/wheel; GitHub Actions Python3.13. Existing warnings retained. Local testing not external validation/production readiness. No external penetration/fairness/monitoring claims.
