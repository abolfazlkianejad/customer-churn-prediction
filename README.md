# SmartPredict — Customer Churn Prediction

SmartPredict is an end-to-end **machine-learning engineering demonstration** for binary customer-churn classification on the IBM Telco Customer Churn dataset. It provides reproducible data validation/splitting, preprocessing, multi-model comparison, validation-only optimization, explainable AI, a locked inference artifact, a **FastAPI** service, and a **Streamlit** dashboard that calls that service over authenticated HTTP.

> **Status: portfolio / research demonstration, not a validated commercial or production decision system.** Local tests, browser checks, and artifact reproduction are not claims of external validation, calibration acceptance, fairness, monitoring, or production readiness. **Docker runtime and remote GitHub Actions are not claimed verified.**

## What This Project Demonstrates

- **Modular ML engineering:** typed configuration, strict data validation, deterministic stratified splitting, and training-only preprocessing with the same saved pipeline used at inference.
- **Evaluation discipline:** multi-model validation comparison, validation-only Optuna development, locked decision-threshold analysis, honest final-test reporting, and explicit documentation of test-set inspection history and statistical limits.
- **Explainability:** offline SHAP TreeExplainer global and local explanations from the saved bundle, with no causality claim.
- **Inference service:** FastAPI with `X-API-Key`, validated artifact loading, structured errors, strict request limits, single/batch prediction, and safe model metadata.
- **Presentation layer:** Streamlit dashboard using HTTPX to call FastAPI, with schema-driven forms and atomic CSV batch chunks; the dashboard never loads model artifacts or duplicates preprocessing.
- **Quality discipline:** pytest suites for core, API, deployment, optimization, dashboard, and documentation; Ruff, Mypy, compile checks, and CI configuration.
- **Deployment preparation:** pinned CPU runtime, optional Docker packaging with read-only artifact mounts, non-root container user, and manual Render/Streamlit Cloud preparation without a production-readiness claim.

These are implemented capabilities in this repository; limitations and unverified operational claims remain documented in the sections below.

## Business problem

Telecommunications companies need prioritization signals for retention, customer support, and capacity planning. Given one raw customer record, SmartPredict returns a binary churn indication (`Churn=Yes` versus `No`) and a positive-class probability. The operational label is **not a causal effect** and should not automatically trigger customer treatment or account action without business, privacy, fairness, and human-review controls.

- **Positive class:** `1`, `Churn=Yes`.
- **Negative class:** `0`, `Churn=No`.
- **Locked decision rule:** `P(Churn=Yes) >= 0.46`.
- **Do not rethreshold in Streamlit.** The backend returns `threshold`.
- **No `customerID` model feature.** The identifier is preserved only for alignment/output.

## Main capabilities

- strict raw-data contract and quality reports;
- deterministic stratified train/validation/test splitting, seed `42`;
- training-only median/most-frequent imputation, scaling, one-hot encoding, unknown-category handling;
- four candidate models, validation-only selection, no test tuning;
- seeded 5-fold cross-validation and optional pinned Optuna optimization;
- locked **XGBoost 3.1.2**, **scikit-learn 1.9.1**, joblib artifact bundle, schema/artifact integrity checks;
- probability and confusion-matrix metrics, calibration **diagnostics only**, no calibrator claim;
- **SHAP TreeExplainer** global/local explanations, no retraining;
- FastAPI single/batch inference, `X-API-Key`, strict request limits, sanitized errors, safe model metadata, authenticated health;
- Streamlit Overview, Customer Prediction, Batch Prediction, Model Information; schema-driven forms; atomic chunks; safe CSV download;
- unit/API/dashboard/docs tests, Ruff, Mypy, byte-compilation, wheel build, coverage, GitHub Actions configuration;
- optional CPU Docker packaging; **actual Docker runtime remains unverified in the current environment**.

## Technology stack

| Area | Technologies / version evidence |
|---|---|
| Language | Python **3.13.4**; package `requires-python >=3.13` |
| Core ML | scikit-learn **1.9.1**, XGBoost **3.1.2**, NumPy **2.3.5**, pandas **2.3.0**, joblib **1.5.3** |
| Optimization | Optuna **5.1.0** for development optimization; explicit Optuna SQLAlchemy cleanup; not required for runtime inference |
| API | FastAPI **0.165.0**, Pydantic **2.13.3**, Uvicorn **0.54.0** |
| Dashboard | Streamlit **1.68.0**, HTTPX **0.28.1**; no dashboard model-artifact loading |
| Explainability | SHAP **0.54.1**; `shap_tree` |
| Testing/quality | pytest **9.2.0**, pytest-cov, Ruff, Mypy, `python -m build`; Python 3.13 CI |
| Deployment | `src`-layout package, optional CPU Docker, read-only artifact mounts, non-root container user |

Dependency truth: `requirements.txt` pins local runtime; `requirements-dev.txt` pins development tools; `requirements-runtime.txt` pins the smaller CPU inference image; `dashboard/requirements.txt` contains separate dashboard dependencies; `pyproject.toml` contains package metadata and minimum ranges. **For reproducibility use the pinned files, not only minimum ranges.** Model metadata records exact artifact software versions.

## Architecture

```mermaid
flowchart LR
    Raw[Data Input<br/>IBM Telco CSV] --> Validate[Data Validation<br/>strict contract]
    Validate --> Split[Deterministic stratified split<br/>train / validation / test]
    Split --> Preprocess[Training-only preprocessing<br/>impute / scale / one-hot]
    Preprocess --> Train[Model Training<br/>candidate comparison / optional Optuna]
    Train --> Evaluate[Model Evaluation<br/>validation-only selection<br/>locked final-test report]
    Evaluate --> Artifacts[Model Artifacts<br/>XGBoost + preprocessor + metadata<br/>integrity checked]
    Artifacts --> API[FastAPI<br/>X-API-Key /api/v1]
    API --> Core[SmartPredict Core<br/>predict_from_raw / saved preprocessor]
    API --> Dashboard[Streamlit Dashboard]
    Dashboard -->|Streamlit server-side secrets<br/>HTTPX JSON| API
    Browser[Browser user] -->|no API key exposed| Dashboard
    API --> SHAP[SHAP CLI explanations<br/>no dashboard model loading]
```

The actual serving path is:

```text
Browser
  → Streamlit (server-side Streamlit secrets)
  → typed HTTPX Client
  → FastAPI /api/v1 with X-API-Key
  → SmartPredict Core predict_from_raw
  → saved preprocessing pipeline + saved XGBoost + saved threshold
```

Streamlit does **not** load `best_model.joblib`, `preprocessing_pipeline.joblib`, or duplicate preprocessing. FastAPI does **not** read dashboard secrets. There is no separate Streamlit Docker service in the current Compose file. See [architecture](docs/architecture.md).

## Repository structure

```text
SmartPredict/
├── README.md
├── pyproject.toml
├── requirements.txt                 # pinned local runtime
├── requirements-dev.txt             # pinned test/lint/type tools
├── requirements-runtime.txt         # pinned minimal CPU inference image
├── Dockerfile
├── docker-compose.yml
├── .dockerignore / .gitignore
├── .env.example                     # placeholders only
├── configs/data.yaml                # raw schema, ranges, categories, split contract
├── configs/train.yaml               # models, preprocessing, evaluation, Optuna
├── src/smartpredict/
│   ├── core/ config/ data/ features/
│   ├── models/ evaluation/ optimization/ explainability/
│   ├── api/                         # FastAPI app, schemas, guards, safe errors
│   ├── deployment/                  # authenticated container health probe
│   └── cli/                         # prepare_data, train, optimize, explain, serve
├── dashboard/                       # app, pages, components, HTTPX client, tests
│   ├── app.py pages/ components/
│   └── requirements.txt
├── artifacts/models/                # local locked bundle; not blindly committed
├── artifacts/reports/               # existing evidence; not model inference input secrets
├── artifacts/plots/ artifacts/explainability/ artifacts/optimization/
├── data/raw/ data/processed/        # local data; excluded from Git/Docker
├── scripts/inference_smoke.py
├── tests/                           # core API/model/security/deployment tests
├── docs/                            # architecture/evaluation/API/dashboard/Docker
├── reports/production_readiness/    # evidence, not runtime dependencies
└── .github/workflows/ci.yml        # local YAML validated; remote CI not claimed
```

Generated `.venv`, `__pycache__`, caches, `build`, `dist`, `.egg-info`, coverage, local secrets, logs, and local data are not source. **No license is added or inferred.** See Phase 6 portfolio notes.

## Installation

### Prerequisites

- Python **3.13.4**.
- Git, pip, a virtual environment.
- Local raw CSV `data/raw/telco_customer_churn.csv` for training/data preparation; inference requires trusted local artifacts.
- For Streamlit, install `dashboard/requirements.txt` in addition to core.
- Docker only for the optional container workflow; no Docker runtime success is asserted.

### Windows PowerShell

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -r dashboard\requirements.txt
python -m pip install --no-deps -e .
```

### POSIX shell

```bash
python3.13 --version
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -r dashboard/requirements.txt
python -m pip install --no-deps -e .
```

Runtime-only installation uses `requirements-runtime.txt`; `pyproject.toml` metadata does not replace exact pins. No unnecessary dependency is required for reading this documentation.

## Environment configuration

Never commit real secrets. `.env`, `.env.*`, `.streamlit/secrets.toml`, local data, and local artifacts are ignored as applicable; placeholder-only `.env.example` and `.streamlit/secrets.toml.example` are templates. Never print key values in terminal output, screenshots, logs, reports, or GitHub.

### FastAPI `.env` / environment

```text
SMARTPREDICT_ENVIRONMENT=development
SMARTPREDICT_CONFIGS_DIR=configs
SMARTPREDICT_ARTIFACTS_DIR=artifacts
SMARTPREDICT_MODELS_DIR=artifacts/models
SMARTPREDICT_REPORTS_DIR=artifacts/reports
SMARTPREDICT_API_KEY=<inject-a-unique-nonempty-ASCII-secret>
SMARTPREDICT_API_KEY_HEADER=X-API-Key
SMARTPREDICT_ALLOW_UNAUTHENTICATED=false
SMARTPREDICT_API_HOST=127.0.0.1
SMARTPREDICT_API_PORT=8000
SMARTPREDICT_API_PREFIX=/api/v1
SMARTPREDICT_MAX_REQUEST_BYTES=1000000
SMARTPREDICT_MAX_BATCH_RECORDS=1000
SMARTPREDICT_LOG_LEVEL=INFO
SMARTPREDICT_LOG_FORMAT=json
SMARTPREDICT_LOG_TO_FILE=false
SMARTPREDICT_HEALTHCHECK_URL=http://127.0.0.1:8000/api/v1/health
SMARTPREDICT_HEALTHCHECK_TIMEOUT_SECONDS=3.0
```

| API setting | Secure default |
|---|---|
| `SMARTPREDICT_ALLOW_UNAUTHENTICATED` | `false` |

Full safe example: `.env.example`. Use `.env` only locally with restrictive filesystem permissions; production should use a secret manager/environment injection. `SMARTPREDICT_API_KEY` is required when authentication is enabled. Production cannot disable authentication. `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true` is only a local/testing escape and is rejected in production; do not recommend or use it for deployment. Keep `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`.

Generate a key with a trusted secrets manager or `secrets.token_urlsafe`, **without printing it in output**, store it in ignored local configuration or inject it directly, and never put it in command history. Do not rotate automatically. If a real key was shared, committed, logged, or otherwise exposed, rotate it manually; see `docs/docker.md` and [final security audit](reports/production_readiness/final_security_audit.md).

### Streamlit server-side secrets

```powershell
# Only create a local file if one does not already exist; never overwrite a key.
if (-not (Test-Path .streamlit\secrets.toml)) {
    Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
}
```

Set server-side `SMARTPREDICT_API_BASE_URL=http://127.0.0.1:8000`, `SMARTPREDICT_API_PREFIX=/api/v1`, `SMARTPREDICT_API_KEY` to the **same** key configured for FastAPI, and `SMARTPREDICT_API_KEY_HEADER=X-API-Key`. `SMARTPREDICT_CONNECT_TIMEOUT=5.0` and `SMARTPREDICT_READ_TIMEOUT=30.0` are safe defaults. Equivalent server environment variables are supported; secrets are not accepted in page inputs/URLs, are not rendered, and are not browser JavaScript. Use `replace-with-a-unique-ascii-secret` only to understand the template, never as a real key. See `.streamlit/secrets.toml.example` and [dashboard docs](docs/dashboard.md).

## Dataset and data preparation

Dataset: **IBM Telco Customer Churn**, `data/raw/telco_customer_churn.csv`, UTF-8-sig CSV, comma, **7,043 rows × 21 columns**, `customerID`, 19 model candidates, target `Churn`, positive `Yes`, negative `No`. No duplicate IDs or blocking validation errors in supplied data; `customerID` is dropped from modeling. Source fingerprint SHA-256 is recorded in `artifacts/reports/dataset_metadata.json`. `data/` is local/untracked and excluded from Docker.

Target `Churn` is required for training/evaluation, optional at inference. Unknown categories at inference are rejected; training-only imputers learn from train. Unknown extra CSV columns are ignored by API, but dashboard CSV schema checks still apply. Never silently repair missing target or unknown values. The supplied 11 blank `TotalCharges` values are reported and training-imputed as described in `docs/model_evaluation.md`.

### Prepare data

```powershell
# Do not run against the locked artifacts unless you intend to replace/regenerate them.
python -m smartpredict.cli.prepare_data `
  --data-config configs\data.yaml `
  --train-config configs\train.yaml `
  --output-dir data\processed `
  --reports-dir artifacts\reports
```

Actual `prepare_data` arguments are `--data-config`, `--train-config`, `--output-dir`, `--reports-dir`, `--allow-invalid`. **Default invalid policy is strict**; `--allow-invalid` writes reports but is not a recommendation to train on invalid data. Review `configs/data.yaml` for ranges/categories and preserve train-only fitting.

### Model training (optional; not needed for locked inference)

Use **separate output directories** and do not overwrite existing user artifacts. The current task does not retrain. Existing locked `artifacts/models` should remain read-only for serving.

```powershell
python -m smartpredict.cli.train `
  --data-config configs\data.yaml `
  --train-config configs\train.yaml `
  --models-dir .local\trained\models `
  --reports-dir .local\trained\reports `
  --plots-dir .local\trained\plots
```

Actual `train` options include `--overwrite`, `--decision-threshold`. **Do not use `--overwrite` on locked artifacts**, and do not change `0.46` to improve reported test metrics. Omit `--decision-threshold` to preserve existing policy. `--overwrite` replaces configured artifact names. New hyperparameters/model selection require separate validation and a fresh untouched evaluation; output is not automatically deployed. See [model evaluation](docs/model_evaluation.md).

### Optional Optuna (not required for current inference)

```powershell
python -m smartpredict.cli.optimize --output-dir .local\optimization --n-trials 12 --resume
```

Actual options include `--n-trials`, `--timeout-seconds`, `--seed`, `--metric`, `--direction`, `--model-type`, `--cv-folds`, `--study-name`, `--resume`, `--data-config`, `--train-config`. Optuna reads training + validation only, never final test; `optimized_candidate_deployed=false`. Do not output into locked `artifacts/optimization` unless explicitly intended. `--resume` requires an existing matching persisted study. No claim of global optimum. The **current FastAPI inference runtime does not require Optuna**.

### SHAP (no retraining)

```powershell
python -m smartpredict.cli.explain --output-dir .local\explainability --sample-size 100 --local-examples 3
```

Actual options include model/report/data/train paths and `--overwrite`. SHAP uses saved bundle + validation, no test tuning, not causality. Do not `--overwrite` existing evidence unless intended.

## Model evaluation results

Source of truth: `artifacts/models/model_metadata.json`, `artifacts/reports/final_test_report.json`, `artifacts/reports/model_comparison.json`, and `reports/production_readiness/ml_evaluation_review.md`. Values below are reproduced from those files, not recalculated in this documentation phase.

**Data/split:** 7,043 total; train **4,930**; validation **1,056**; test **1,057**; stratified 70/15/15 seed 42; no pairwise index overlap. Train positives 1,308 / negatives 3,622; validation 280 / 776; test **281 / 776**. Raw inference fields **20** including `customerID`, optional `Churn`, 19 raw model fields; **45 transformed features**. The test split has been inspected historically and is **not a newly sealed future test**.

### Validation model comparison (XGBoost selected)

| Model | Validation ROC-AUC | Validation F1 | Validation recall |
|---|---:|---:|---:|
| **XGBoost selected** | **0.8458924** | 0.5880077 | 0.5428571 |
| Logistic Regression | 0.8453125 | 0.6182495 | 0.5928571 |
| Decision Tree | 0.8387242 | 0.6137566 | 0.6214286 |
| Random Forest | 0.8383215 | 0.5770000 | 0.5286000 |

Primary metric `roc_auc`, maximize. XGBoost validation ROC-AUC `0.8458923969072164`; Logistic Regression `0.8453124999999999`; delta only `+0.0005798969072165`. **Paired bootstrap 95% CI `[-0.01014730017298474, +0.010918637043323184]`, includes zero; no statistically significant XGBoost advantage is established.** Logistic Regression can be competitive and has stronger validation F1/recall. `optimized_candidate_deployed=false`.

### Locked isolated test result (`n=1057`, threshold 0.46)

| Metric | Value |
|---|---:|
| ROC-AUC | **0.8376128151** |
| Average Precision | **0.6636664291** |
| Accuracy | **0.7937559130** |
| Precision (Churn=Yes) | **0.6307053942** |
| Recall (Churn=Yes) | **0.5409252669** |
| F1 (Churn=Yes) | **0.5823754789** |
| Brier score | **0.1374923862** |
| Log loss | **0.4237773585** |

Confusion matrix `[[TN,FP],[FN,TP]] = [[687,89],[129,152]]`; `TN=687 FP=89 FN=129 TP=152`. Existing independent reproduction returned zero numerical delta. ROC-AUC/Average Precision threshold-independent; other listed metrics at **0.46**. No claim of future performance. Brier/log-loss descriptive, no calibrator. Equal-width calibration diagnostic `max_absolute_gap=0.0376464972`, bins counts `[573,202,150,89,43]`, small bins unstable. **Calibration acceptance: NOT VERIFIED.**

### Decision threshold methodology

- Threshold selection uses **validation probabilities only**, never final test labels, at `criterion=weighted_score`, precision weight `.25`, recall `.50`, F1 `.25`, `min_precision=.60`, `min_recall=0`, `min_specificity=0`; candidate `.05.. .95` step `.01` plus `.50`.
- `label = probability >= threshold`; locked saved `decision_threshold=0.46`; `source_split=validation`; `threshold_changed_after_test_evaluation=false`.
- Against `.50`, `.46` has higher validation recall and **7 fewer FN but 17 more FP** (validation FN 121 vs 128; FP 102 vs 85), with lower precision/specificity. Its validation selection score `.5831775` vs `.5787681` at `.50`.
- Illustrative costs `false_positive=1`, `false_negative=4`, `basis=illustrative_only`, no measured customer economics; `expected_cost` scenario not deployment evidence.
- No business-value claim; choose recall/precision policy separately and revalidate without test tuning. No `0.5` silent reversion. See `docs/model_evaluation.md`.

### Explainability

`python -m smartpredict.cli.explain` produces global mean-absolute SHAP and three local examples by default from saved bundle and validation data. No FastAPI SHAP endpoint or Streamlit SHAP claim. SHAP is model attribution, not causality/calibration/fairness. Existing `artifacts/explainability/` retained.

## FastAPI setup and usage

Start backend in one shell after activating environment and injecting `SMARTPREDICT_API_KEY`:

```powershell
python -m smartpredict.cli.serve --host 127.0.0.1 --port 8000
# Actual local dev variant: `--reload` is development-only.
```

```powershell
# Do not print the real key. Use an environment/secret-manager value in a header.
$headers = @{ 'X-API-Key' = $env:SMARTPREDICT_API_KEY }
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health -Headers $headers
```

OpenAPI `/docs` and `/openapi.json` are framework outputs; authentication/security limits still apply and no public deployment is claimed. Do not paste credentials into URLs or screenshots.

### API routes

| Route | Purpose |
|---|---|
| `GET /api/v1/health` | authenticated artifact readiness; `status`, `artifacts_ready`, `model_loaded`, `preprocessor_loaded`, `model_name` |
| `GET /api/v1/status` | lightweight liveness only; **not readiness** |
| `GET /api/v1/schema` | safe raw schema, required/optional fields, categories/ranges, 19 model inputs, `customerID`, optional target |
| `GET /api/v1/limits` | `max_batch_records`, `max_request_bytes`, `batch_enabled`, supported modes |
| `GET /api/v1/model/info` | `xgboost`, 45 names, `decision_threshold=.46`, safe metadata projection |
| `POST /api/v1/predict` | one raw customer JSON object |
| `POST /api/v1/predict/batch` | `{"records":[...]}` JSON, ordered outputs, atomic request, max limits |

No CSV upload route in FastAPI. No `/predict` shorthand is documented; actual prefix is `/api/v1`. Uniform errors `{"detail":{"code":"...","message":"...", ...}}`. See [API docs](docs/api.md).

### Single prediction

```powershell
$body = @'
{
  "customerID": "DEMO-001",
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70,
  "TotalCharges": 840
}
'@
Invoke-RestMethod http://127.0.0.1:8000/api/v1/predict -Method Post -ContentType application/json -Body $body -Headers $headers
```

Example response shape (values illustrative structure only, not a saved prediction result):

```json
{
  "labels": [0],
  "probabilities": [0.0],
  "feature_names": ["SeniorCitizen"],
  "customer_ids": ["DEMO-001"],
  "n_records": 1,
  "threshold": 0.46
}
```

`feature_names` contains all 45 actual names, not one in this illustration. `labels[0]=1` iff probability >= `.46`, `0` otherwise. Synthetic `DEMO-001` is not customer data. No real output probability is fabricated here.

### Authenticated batch

```json
{"records":[{"customerID":"DEMO-001","gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":70,"TotalCharges":840}]}
```

`POST /api/v1/predict/batch` requires header `X-API-Key`. Maximum **1000** records by default, request body **1,000,000 bytes**, ordered results and no fabricated failed rows. **Authentication**, schema, request-size, batch limits, `X-API-Key`, safe errors, secure artifact loading unchanged.

### Core inference smoke test

```powershell
python scripts\inference_smoke.py --limit 3
```

No credentials printed; no model change. It reports counts, labels, probabilities, and `identifier_used_as_feature`.

## Streamlit dashboard setup

In a second shell:

```powershell
python -m streamlit run dashboard\app.py --server.address 127.0.0.1 --server.port 8501
```

Backend must run separately on FastAPI `127.0.0.1:8000`. Use server-side `.streamlit\secrets.toml`; set same `SMARTPREDICT_API_KEY`, `X-API-Key`, `/api/v1`, safe timeouts. No key is entered in UI. The current app does not require direct `smartpredict` package imports in browser.

### Pages and workflows

1. **Overview** — title `SmartPredict Customer Churn`; `Streamlit → HTTPX → FastAPI → SmartPredict Core`; service health/status, model, schema, limits; no fabricated metrics.
2. **Customer Prediction** — schema-driven raw form, required `*`, validation pre-check, `Get prediction`, backend `POST /api/v1/predict`, result/probability/threshold, safe error, no cached prediction.
3. **Batch Prediction** — `smartpredict` raw CSV, safe UTF-8 header, required fields, no silent invalid rows, sequential atomic JSON chunks, active backend limits, duplicate-ID checks, row order/identifier preservation; `Score CSV`; failed chunks `Some atomic chunks failed.`, no full success on incomplete batch; successful subset only; `Download predictions CSV` (`smartpredict_predictions.csv`).
4. **Model Information** — safe backend `GET /api/v1/model/info`, `xgboost`, `45`, `.46`, safe metadata; no artifact paths/secrets.

Batch CSV uses raw schema names, `customerID`, no target needed; optional `Churn` excluded. Required `GET /api/v1/schema` fields; `NaN`/`Infinity`, invalid numeric/category, duplicate IDs, missing required columns rejected; no blank silently removed. Chunks respect `max_batch_records` and `max_request_bytes`. Failed records have no fabricated predictions. Download has `customer_id,input_index,prediction,churn_label,churn_probability,decision_threshold`, safe spreadsheet cells, no API key/path. See [dashboard docs](docs/dashboard.md).

## Docker

Optional **CPU** `Dockerfile`, `requirements-runtime.txt`, `docker-compose.yml`; Python 3.13 digest-pinned base, non-root UID/GID 10001, no development/Optuna/SHAP extras in inference image, read-only artifact mounts, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, required `SMARTPREDICT_API_KEY`, `X-API-Key`, authenticated `/api/v1/health`, container port 8000. `.dockerignore` excludes secrets/data/Git/caches/artifacts/local outputs. Model artifacts are **not** hidden inside `COPY`; trusted read-only host artifacts required.

```powershell
# Inspect safely first; do NOT print rendered secrets. Set SMARTPREDICT_API_KEY via secret injection.
docker compose config --quiet
docker compose build
docker compose up -d
# ... health/prediction checks with X-API-Key, then ...
docker compose down
```

```powershell
docker build -t smartpredict-churn-api .
```

Actual artifact source `SMARTPREDICT_HOST_MODELS_DIR=./artifacts/models`, `SMARTPREDICT_HOST_REPORTS_DIR=./artifacts/reports`, mounted `:ro`; verify integrity and secure permissions. **No Docker build/Compose runtime/image-layer secret verification is claimed in current environment.** `docker compose config` is not runtime. No `docker compose down -v`, volume deletion, `git clean`, or artifact removal in normal shutdown. No Streamlit service in Compose. See [Docker docs](docs/docker.md).

## Render Free + Streamlit Community Cloud preparation

This repository is prepared for **manual** cloud deployment; no Render/Streamlit Community Cloud service is created or claimed verified. Python **3.13.4**, host `0.0.0.0`, platform `PORT`, production secure defaults, and the minimal CPU pinned runtime are supported by source. No model retraining/threshold/metric change. No secret in repository or screenshot. No commit/push performed.

### Required deployment artifact bundle

Backend artifact root `deployment/bundle`; five files copied **unmodified** from validated source:

```text
deployment/bundle/models/best_model.joblib
deployment/bundle/models/preprocessing_pipeline.joblib
deployment/bundle/models/model_metadata.json
deployment/bundle/reports/model_comparison.json
deployment/bundle/reports/final_test_report.json
```

No `model_metadata.json.pre_contract.json`, raw `data`, `artifacts/optimization/optuna_study.db`, `artifacts/optimization/*`, plots, caches, `.joblib` caches, `.env`, `.streamlit`, keys, or secrets. `configs/data.yaml` + `configs/train.yaml` are required at `SMARTPREDICT_CONFIGS_DIR=configs`. Exact names match `configs/train.yaml.artifacts.bundle_files`, `artifacts/models` + `artifacts/reports` overrides, `build_artifact_paths`, `BUNDLE_FILE_LABELS`, `CHECKSUMMED_LABELS`, `load_validated_bundle`. No `model_comparison` inside `models`; use `reports`. Integrity uses original recorded SHA-256 after unchanged copy. No artifact regeneration. Keep artifacts trusted/read-only; integrity != authenticity.

### Render Free backend

- Root directory repository root; `PYTHON_VERSION=3.13.4`; no full ML training stack beyond pinned `requirements-runtime.txt`.
- Build command:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-runtime.txt
python -m pip install . --no-deps
```

- Start command (actual `python -m smartpredict.cli.serve`, `SMARTPREDICT_API_HOST` + `--host 0.0.0.0`, `--port`, no `SMARTPREDICT_API_PORT` assumption):

```bash
python -m smartpredict.cli.serve --host 0.0.0.0 --port ${PORT:-10000}
```

`PORT` is platform-provided; `${PORT:-10000}` fallback. `SMARTPREDICT_API_HOST=0.0.0.0`. `SMARTPREDICT_API_PORT` not required in startup because explicit `--port`; `SMARTPREDICT_API_PORT` can still configure direct local `serve` default. `--reload` not production. Backend supports Python3.13. No `uvicorn` app import factory mismatch; `create_app()` used. **Render Free resource/startup/sleep/cold-start limits are not verified.**

Render environment variables (secret values manually injected, never printed):

```text
PYTHON_VERSION=3.13.4
SMARTPREDICT_ENVIRONMENT=production
SMARTPREDICT_API_HOST=0.0.0.0
SMARTPREDICT_API_PREFIX=/api/v1
SMARTPREDICT_API_KEY=<unique-nonempty-ASCII-secret-injected-by-Render>
SMARTPREDICT_API_KEY_HEADER=X-API-Key
SMARTPREDICT_ALLOW_UNAUTHENTICATED=false
SMARTPREDICT_CONFIGS_DIR=configs
SMARTPREDICT_MODELS_DIR=deployment/bundle/models
SMARTPREDICT_REPORTS_DIR=deployment/bundle/reports
SMARTPREDICT_LOG_LEVEL=INFO
SMARTPREDICT_LOG_FORMAT=json
SMARTPREDICT_LOG_TO_FILE=false
SMARTPREDICT_MAX_REQUEST_BYTES=1000000
SMARTPREDICT_MAX_BATCH_RECORDS=1000
```

`SMARTPREDICT_API_KEY` required production, no `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true`, no key in URL/logs. `SMARTPREDICT_API_KEY_HEADER=X-API-Key`. `SMARTPREDICT_ARTIFACTS_DIR` not needed when both model/report overrides are set; actual defaults `artifacts`, `artifacts/models`, `artifacts/reports`. No raw data access required. No `SMARTPREDICT_HEALTHCHECK_URL` needed for app, optional manual probe. `SMARTPREDICT_HEALTHCHECK_TIMEOUT_SECONDS=3.0` optional. No `PORT` secret.

### Render Docker deployment

For a Render **Docker web service**, use repository root + `Dockerfile`, no separate pip build/start commands. The image already explicitly includes `deployment/bundle`, runs non-root `app`, binds `0.0.0.0`, and reads platform `PORT`; leave `PORT` Render-provided and do not require `SMARTPREDICT_API_PORT=8000`. `EXPOSE 8000` does not override `PORT`. `CMD ["python", "-m", "smartpredict.cli.serve"]` uses `SMARTPREDICT_API_HOST=0.0.0.0` + `PORT` internally; no force restart. `SMARTPREDICT_API_PREFIX=/api/v1`.

Set **Render Health Check Path: `/health/live`**. This minimal public process-liveness endpoint returns only HTTP200 `{"status":"ok"}`, no key, no artifact readiness, no paths/details. It does **not** replace protected `GET /api/v1/health`.

Render environment variables (secret key manually injected, no value here):

```text
PYTHON_VERSION=3.13.4
SMARTPREDICT_ENVIRONMENT=production
SMARTPREDICT_API_HOST=0.0.0.0
SMARTPREDICT_API_PREFIX=/api/v1
SMARTPREDICT_API_KEY=<unique-nonempty-ASCII-secret-injected-by-Render>
SMARTPREDICT_API_KEY_HEADER=X-API-Key
SMARTPREDICT_ALLOW_UNAUTHENTICATED=false
SMARTPREDICT_MODELS_DIR=/app/deployment/bundle/models
SMARTPREDICT_REPORTS_DIR=/app/deployment/bundle/reports
SMARTPREDICT_CONFIGS_DIR=/app/configs
SMARTPREDICT_LOG_LEVEL=INFO
SMARTPREDICT_LOG_FORMAT=json
SMARTPREDICT_LOG_TO_FILE=false
SMARTPREDICT_MAX_REQUEST_BYTES=1000000
SMARTPREDICT_MAX_BATCH_RECORDS=1000
```

`PORT` is supplied by Render; no `PORT` secret. `SMARTPREDICT_API_PORT` optional fallback only, explicit `--port` overrides. `X-API-Key` same key dashboard. `GET /api/v1/health` requires `X-API-Key`, returns `status=ok`, `artifacts_ready`, `model_loaded`, `preprocessor_loaded`; `GET /api/v1/status` remains protected liveness not readiness. `SMARTPREDICT_HEALTHCHECK_URL` optional internal protected-health override, no key in URL. `POST /api/v1/predict`, `/api/v1/predict/batch`, `GET /api/v1/model/info`, `GET /api/v1/schema`, `GET /api/v1/limits` require `X-API-Key`; no `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true`. App's own `python -m smartpredict.deployment.healthcheck` sends `X-API-Key`. No auth weakening. No production-ready claim.

### Streamlit Community Cloud dashboard

Main file **`dashboard/app.py`**; requirements **`dashboard/requirements.txt`**; Python **3.13.4**; lightweight `streamlit==1.68.0`, `httpx==0.28.1`, `pandas==2.3.0`, no ML training stack. pytest and other testing tools stay in development dependencies. App remains `Streamlit → HTTPX Client → FastAPI → SmartPredict Core`, no model artifacts, no preprocessing, no `smartpredict` backend artifacts, no `joblib`/`xgboost`/`scikit-learn`/`optuna`, no direct model inference. No `PYTHONPATH` model path or key in UI.

Set **Streamlit server-side secrets** (not committed `.streamlit/secrets.toml`, not `st.text_input`, not browser JS):

```toml
SMARTPREDICT_API_BASE_URL = "https://YOUR-RENDER-SERVICE.onrender.com"
SMARTPREDICT_API_PREFIX = "/api/v1"
SMARTPREDICT_API_KEY = "<same-unique-key-as-Render>"
SMARTPREDICT_API_KEY_HEADER = "X-API-Key"
SMARTPREDICT_CONNECT_TIMEOUT = 5.0
SMARTPREDICT_READ_TIMEOUT = 30.0
```

No trailing `/api/v1` in base URL; `SMARTPREDICT_API_PREFIX` adds it. `X-API-Key` same key; no `SMARTPREDICT_ALLOW_UNAUTHENTICATED` dashboard bypass; no `SMARTPREDICT_MODELS_DIR`; no model secret. `SMARTPREDICT_API_KEY` actual value not recorded. `.streamlit/secrets.toml.example` safe placeholder only. Backend CORS is not relied on for security; `X-API-Key` is sent server-side by HTTPX. `verify_tls=true`, no redirects. No external browser credential exposure.

### API health check

Authenticated readiness URL:

```text
GET https://YOUR-RENDER-SERVICE.onrender.com/api/v1/health
X-API-Key: <same-secret-not-printed>
```

Requires `status=ok`, `artifacts_ready=true`, `model_loaded=true`, `preprocessor_loaded=true`. `X-API-Key`, no key query. `GET /api/v1/status` **liveness only, not readiness**. `GET /api/v1/health` no `SMARTPREDICT_ALLOW_UNAUTHENTICATED` bypass. App `python -m smartpredict.deployment.healthcheck` sends `X-API-Key`. **A platform health check that cannot attach `X-API-Key` cannot use `/api/v1/health`; do not weaken auth.** Such platform liveness must use separate `/api/v1/status` only if explicitly intended, while readiness is tested separately with key. No claim Render health-check configuration verified. See `reports/deployment/cloud_deployment_preparation.md`; no production ready.

## Testing

```powershell
python -B -m pytest -q
python -B -m pytest dashboard/tests -q
python -B -m ruff check --no-cache .
python -B -m mypy --config-file pyproject.toml
python -B -m compileall -q src tests dashboard
python -m build --wheel --no-isolation
```

Additional:

```powershell
python -B -m pytest -q --cov=smartpredict --cov-report=term-missing
python -B -m pytest tests\test_documentation.py -q
python -B -m pytest tests\test_optimization\test_study.py tests\test_optimization\test_optimization_pipeline.py -q -W error::ResourceWarning
python scripts\inference_smoke.py --limit 3
```

**Do not suppress warnings.** Current known warnings include upstream pytest `CallSpec2`, Starlette `httpx2`, Optuna experimental/user warnings, Streamlit `use_container_width`, not production failures. Local CI is not remote CI. Current measured historical results and exact latest phase output are in `reports/production_readiness/`; Phase 6 final portfolio report records **actual current** commands/results. No test is removed to make output cleaner.

## Model limitations

- Small historical IBM Telco dataset; no external/future/temporal validation; no customer-group CV; no real-time outcomes; `customerID` no feature.
- No commercial/causal/fairness/privacy/regulatory validation; no group fairness audit; no monitoring/drift; no production incident process; no guarantee of future performance.
- **No statistical superiority** vs Logistic Regression; no nested sealed model-selection claim; already-inspected final test cannot prove unbiased future tuning.
- No calibration model/acceptance; output probability not guaranteed calibrated; no business cost evidence; `.46` not universally optimal.
- SHAP not causality; explanation not correctness; no silent unknown category; no imputation of raw inference unknown target; no safe automated churn treatment.
- Artifact integrity/checksum is not authenticity/provenance; external trusted artifact source/signature required; no model signing claim. No secure secret rotation automated.
- Fresh source checkout needs trusted artifacts; generated artifacts ignored for Git hygiene, not asserted tracked; no fresh Docker reproducibility claim.

## Security considerations

- `X-API-Key`, `SMARTPREDICT_API_KEY_HEADER`, secure required key, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, production rejection of unauthenticated opt-in; no auth weakening.
- `RequestGuardsMiddleware` body/batch/auth handling; strict raw validation; sanitized 400/401/413/422/500/503 responses; no raw internals/customer data in errors; safe `__repr__`; no secret logging; server-side-only Streamlit config; `verify_tls=True`; no redirects; HTTPX pool close.
- secure artifact loading, `load_validated_bundle`, schema/version/feature/class/threshold checks, safe path boundary, integrity; trusted read-only artifacts; no untrusted joblib; no artifact authenticity claim.
- `.gitignore`, `.dockerignore`, no `.env`/`.streamlit` secrets in images; no secrets in docs/screenshots/CSV; no credential printing; no automatic history rewrite/rotation; no external penetration test.
- no CORS broadening, no debug, no unauthenticated production; no claims of TLS termination/rate limiting/WAF/DDoS/audit/fairness. Deployment still needs TLS, network policy, human auth review, incident response, monitoring. `X-API-Key` alone is not full production security.
- Local `.streamlit/secrets.toml` presence does not prove key rotation. **Real credential rotation and Git-history secret remediation require manual verification; no production-ready claim.** See `docs` and `reports/production_readiness/final_security_audit.md`.

## Known limitations

- Docker daemon/current runtime, remote GitHub Actions, actual image secrets, secret rotation, external security testing **not verified**.
- No license chosen; no release/publication; no remote setting changed; no commit/push performed.
- No Streamlit Docker service; no production screenshots hiding secrets claim; no automated deployment; no monitoring; no model registry/rollback.
- No performance/soak/concurrency/cross-platform guarantee; no future-data revalidation; no full accessibility/WCAG certification; no manual screen-reader audit.
- Existing warnings retained; no `production-ready` declaration. Existing generated caches/artifacts not removed in Phase 1. See [final security audit](reports/production_readiness/final_security_audit.md), [Docker runtime verification](reports/production_readiness/docker_runtime_verification.md), [final operational verification](reports/production_readiness/final_operational_verification.md), and [cloud deployment preparation](reports/deployment/cloud_deployment_preparation.md).

## Future improvements

Prioritize fresh sealed external validation; temporal/group splits; fairness/privacy/PII review; calibration on separate validation with frozen test; business-cost analysis; drift/monitoring; human review; model registry/versioning/signing/rollback; structured audit logs; containerized Streamlit if needed; actual Docker/CI verification; secret rotation; load/soak testing; accessibility; **choose license only with user authorization**. Do not add dependencies or production features without tests. Do not retune `.46` on current final test.

## Documentation and evidence

- [Architecture](docs/architecture.md)
- [Model evaluation](docs/model_evaluation.md)
- [API](docs/api.md)
- [Streamlit dashboard](docs/dashboard.md)
- [Docker](docs/docker.md)
- [Phase reports](reports/production_readiness/)
- [Final operational verification](reports/production_readiness/final_operational_verification.md)
- [Final security audit](reports/production_readiness/final_security_audit.md)
- [Docker runtime verification](reports/production_readiness/docker_runtime_verification.md)
- [Cloud deployment preparation](reports/deployment/cloud_deployment_preparation.md)
