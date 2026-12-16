# SmartPredict — Customer Churn Prediction

SmartPredict is an end-to-end **machine-learning web application** for binary customer-churn prediction on the IBM Telco Customer Churn schema. The repository in this workspace provides the **Node.js 22 + Express 5 Backend-for-Frontend (BFF) and React + TypeScript + Vite Dashboard**, which integrates securely over authenticated HTTP with the separately hosted **FastAPI + XGBoost ML inference service**.

> **Release Verdict: READY FOR RELEASE CANDIDATE — EXTERNAL VERIFICATION REQUIRED**
> Security hardening, TypeScript validation (`tsc --noEmit`), automated unit/integration tests (`25/25` passing), Vite production builds, dependency security audit (`0` vulnerabilities across `210` packages), and public Render liveness (`GET /health/live` -> HTTP `200`) are verified. Live authenticated prediction requests (`/api/v1/predict`, `/api/v1/predict/batch`, `/api/v1/health`) remain **BLOCKED** in this environment until a valid `SMARTPREDICT_API_KEY` is supplied server-side.

---

## 1. Project Overview

SmartPredict predicts whether a telecommunications customer record corresponds to churn (`1`, `Churn = Yes`) or retention (`0`, `Churn = No`) alongside a positive-class probability and locked decision threshold (`0.46`).

- **Positive class:** `1` (`Churn = Yes`, classified when `probability >= 0.46`)
- **Negative class:** `0` (`Churn = No`, classified when `probability < 0.46`)
- **Production ML model:** XGBoost (`45` transformed features, threshold `0.46`)
- **Identifier handling:** `customerID` is preserved for row alignment and CSV exports and is never used as a model feature.
- **Boundary of predictions:** All live scoring is executed exclusively by the backend ML service; no model artifacts or probabilities are fabricated in the browser.

---

## 2. Live Demo & Production API Notice

The production Python/FastAPI ML backend is hosted separately at:

- **Base URL:** `https://customer-churn-prediction-4lza.onrender.com`
- **Public liveness route:** `GET /health/live` (verified HTTP `200`, returns `{"status":"ok"}`)
- **Protected ML routes (`/api/v1/*`):** Require the `X-API-Key` header (verified unauthenticated `GET /api/v1/health` rejects requests with HTTP `401`).

### Operational Characteristics
- **Render Free-Tier Cold Starts:** After idle periods, initial requests to Render may take several seconds to respond. The React dashboard surfaces a cold-start notice after `3.5s` and distinguishes timeouts/cold starts from authentication errors on the **API Status** page.
- **When `SMARTPREDICT_API_KEY` is not set:**
  - Read-only inspection routes (`/dashboard-api/schema`, `/dashboard-api/limits`, `/dashboard-api/model/info`) serve sanitized metadata from the local `deployment/bundle` fallback and visibly mark the source as **Local Bundle Fallback**.
  - Prediction routes (`POST /dashboard-api/predict`, `POST /dashboard-api/predict/batch`) fail closed with HTTP `503` (`api_key_not_configured`) rather than inventing scores.

---

## 3. Architecture Diagram

```mermaid
flowchart LR
    Browser[Browser User<br/>No API keys or secrets] --> React[React + Vite Dashboard<br/>Overview · API Status · Customer · Batch · Model Info]
    React -->|Same-origin HTTP<br/>/dashboard-api/*| Express[Express 5 BFF Proxy<br/>Auth injection · CORS · Rate limit · SSRF guard]
    Express -->|X-API-Key over HTTPS<br/>GET retries / Single-flight POST| FastAPI[Production FastAPI Service<br/>customer-churn-prediction-4lza.onrender.com]
    FastAPI --> Core[SmartPredict ML Core<br/>Validation & Preprocessing]
    Core --> Model[Production XGBoost Model<br/>45 features · threshold 0.46]
    Express -.->|Read-only fallback when<br/>upstream / key unavailable| Bundle[deployment/bundle<br/>Metadata · Schema · Reports]
```

### Key Architectural Boundaries
- **Server-side credential isolation:** `SMARTPREDICT_API_KEY` exists solely in the Express server environment (`process.env`). Browser bundles never receive or store API credentials.
- **Production static hosting:** Running `npm run build && npm start` serves the compiled `dist/` React SPA directly from Express alongside `/dashboard-api/*` and optional `/api/v1/*` endpoints on port `3000`.

---

## 4. Model Summary & Verified Metrics

Source artifacts in `deployment/bundle/models/model_metadata.json`, `deployment/bundle/reports/model_comparison.json`, and `deployment/bundle/reports/final_test_report.json`:

| Property | Value |
|---|---|
| Selected model | `xgboost` (`XGBClassifier`) |
| Transformed features | `45` (from `19` raw model inputs + `customerID`, optional `Churn`) |
| Locked decision threshold | `0.46` (`source_split = validation`, `criterion = weighted_score`) |
| Dataset split | IBM Telco Customer Churn (`7,043` rows: train `4,930`, validation `1,056`, test `1,057`, seed `42`) |
| Experimental candidates (C6–C9) | Retained as non-production experiments (`optimized_candidate_deployed = false`) |

### Validation Model Comparison (`n = 1,056`)

| Model | Validation ROC-AUC | Validation F1 | Validation Recall |
|---|---:|---:|---:|
| **XGBoost (Selected)** | **0.8459** | 0.5880 | 0.5429 |
| Logistic Regression | 0.8453 | 0.6182 | 0.5929 |
| Decision Tree | 0.8387 | 0.6138 | 0.6214 |
| Random Forest | 0.8383 | 0.5770 | 0.5286 |

### Locked Isolated Test Results (`n = 1,057`, threshold `0.46`)

| Metric | Value |
|---|---:|
| ROC-AUC | **0.8376** |
| Average Precision | **0.6637** |
| Accuracy | **0.7938** |
| Precision (`Churn = Yes`) | **0.6307** |
| Recall (`Churn = Yes`) | **0.5409** |
| F1 (`Churn = Yes`) | **0.5824** |
| Brier Score | **0.1375** |
| Log Loss | **0.4238** |

Confusion matrix `[[TN, FP], [FN, TP]] = [[687, 89], [129, 152]]`.

---

## 5. Dashboard Capabilities & Screenshots

The React dashboard provides five operational views:

1. **Overview (`src/client/pages/OverviewPage.tsx`)**: Displays public Render liveness status/latency badge, authenticated readiness cards, active model card (`xgboost`, `45` features, `0.46`), historical final-test metrics chart, raw schema summary, and operational batch limits with explicit **Live Production API** vs. **Local Bundle Fallback** badges.
2. **API Status (`src/client/pages/ApiStatusPage.tsx`)**: Runs `/dashboard-api/diagnostics` to inspect Render liveness, response latency, cold-start detection (`>= 5,000 ms`), authentication verification (`not_configured`, `verified`, `unauthorized`, `forbidden`, `unverified_upstream_error`), and backend operational limits.
3. **Customer Prediction (`src/client/pages/CustomerPredictionPage.tsx`)**: Schema-driven 20-field single-customer form with **Load sample customer** (`DEMO-001`), **Reset**, client-side validation (`validateRecord`), single-flight POST protection, and distinct `Churn` / `No Churn` result display.
4. **Batch Prediction (`src/client/pages/BatchPredictionPage.tsx`)**: Validates `.csv` uploads (`<= 25 MiB`, `<= 50,000` rows), checks required columns and duplicate IDs, slices valid rows into atomic JSON chunks honoring `max_batch_records` and `max_request_bytes`, reports live chunk progress, filters results (`All` / `Churn` / `No Churn` + `customer_id` search), renders distribution bars, and exports formula-safe CSV (`smartpredict_predictions.csv`).
5. **Model Information (`src/client/pages/ModelInfoPage.tsx`)**: Displays read-only model card, searchable list of all `45` transformed features, and redacted public metadata (no local file paths or integrity digests exposed).

### Visual Gallery

> *Note: The images in `docs/images/` are reference screenshots from the original portfolio layout illustrating the core dashboard workflows (`Overview`, `Customer Prediction`, `Prediction Result`, `Batch Prediction`, `Model Information`). The dedicated `API Status` diagnostics page added in the Node.js + React implementation is not pictured below.*

![Dashboard Overview](docs/images/dashboard-overview.png)
![Customer Prediction Form](docs/images/single-prediction.png)
![Prediction Result](docs/images/prediction-result.png)
![Batch Prediction](docs/images/batch-prediction.png)
![Model Information](docs/images/model-information.png)

---

## 6. API Integration Architecture

Communication between the React UI, Express BFF, and Render FastAPI service is governed by `src/server/upstreamClient.ts` and `src/client/api.ts`:

- **Dedicated Proxy Namespace (`/dashboard-api/*`):**
  - `GET /dashboard-api/diagnostics` — checks public `/health/live`, authenticated `/api/v1/health`, and `/api/v1/limits`.
  - `GET /dashboard-api/health`, `/status`, `/schema`, `/limits`, `/model/info` — proxy upstream `GET` routes with transparent bundle fallback only for non-prediction metadata routes (`schema`, `limits`, `model/info`).
  - `POST /dashboard-api/predict` & `POST /dashboard-api/predict/batch` — authenticated pass-through with strict request validation and zero fabricated fallback predictions.
- **Retry & Timeout Policy:**
  - Socket connect timeout (`10s`) and read timeout (`45s`) configured explicitly on `http`/`https` requests to handle Render cold starts.
  - Safe `GET` requests retry on `429` (`Retry-After` honored up to `30s`), `502`, `503`, `504`, connection errors, and timeouts with exponential backoff. `401`, `403`, and `500` never retry.
  - **`POST` prediction requests NEVER retry automatically** and enforce a browser-side in-flight lock to prevent duplicate billing or scoring submissions.
- **Strict Response Validation (`src/server/responseValidators.ts` & `src/client/api.ts`):** Rejects malformed JSON, mismatched `feature_names.length !== feature_count`, non-binary labels (`0`/`1`), out-of-range probabilities (`[0, 1]`), invalid thresholds, or mismatched `n_records` lengths.

---

## 7. Local Setup & Installation

### Prerequisites
- **Node.js 22+** and **npm**

### Install & Run (Development)

```bash
git clone <repository-url>
cd <repository-dir>
npm install
cp .env.example .env
# Edit .env and set SMARTPREDICT_API_KEY=<your-render-api-key> if calling live protected endpoints
npm run dev
```

The server listens on `http://127.0.0.1:3000`.

### Build & Run (Production Mode)

```bash
npm run build
npm start
```

`npm start` launches Express with `NODE_ENV=production` serving the compiled static bundle from `dist/`.

---

## 8. Environment Variables

All configuration placeholders are documented in `.env.example`:

| Variable | Default | Description |
|---|---|---|
| `PORT` | `3000` | HTTP port for the Express + React server |
| `SMARTPREDICT_ENVIRONMENT` | `development` | `development`, `test`, or `production` |
| `SMARTPREDICT_ALLOW_UNAUTHENTICATED` | `false` | Local-only bypass for `/api/v1/*` routes; forced `false` in production |
| `SMARTPREDICT_ALLOW_LOCAL_UPSTREAM` | `false` | Allows HTTP/loopback upstream URLs in non-production tests only; forced `false` in production |
| `SMARTPREDICT_API_BASE_URL` | `https://customer-churn-prediction-4lza.onrender.com` | HTTPS origin of the upstream FastAPI ML service |
| `SMARTPREDICT_API_KEY` | *(empty)* | Server-side API key injected into `X-API-Key` for upstream `/api/v1/*` requests |
| `SMARTPREDICT_API_KEY_HEADER` | `X-API-Key` | Header name used for API key authentication (`[A-Za-z0-9-]+`) |
| `SMARTPREDICT_ALLOWED_ORIGINS` | *(empty)* | Comma-separated additional allowed CORS origins (wildcards rejected) |
| `SMARTPREDICT_RATE_LIMIT_WINDOW_MS` | `60000` | Sliding window duration in milliseconds |
| `SMARTPREDICT_RATE_LIMIT_MAX_REQUESTS` | `120` | General endpoint request cap per client IP per window |
| `SMARTPREDICT_RATE_LIMIT_PREDICT_MAX` | `30` | Stricter prediction endpoint cap (`POST /predict`, `/predict/batch`) per window |
| `SMARTPREDICT_CONNECT_TIMEOUT_MS` | `10000` | Upstream TCP connect timeout in milliseconds |
| `SMARTPREDICT_READ_TIMEOUT_MS` | `45000` | Upstream socket read timeout in milliseconds |
| `SMARTPREDICT_GET_MAX_RETRIES` | `2` | Maximum retries on idempotent upstream `GET` failures (capped at `4`) |
| `SMARTPREDICT_MAX_BATCH_RECORDS` | `1000` | Default maximum records per batch request |
| `SMARTPREDICT_MAX_REQUEST_BYTES` | `1000000` | Maximum JSON body size (`1,000,000` bytes) |
| `SMARTPREDICT_CONFIGS_DIR` | `configs` | Directory containing `data.yaml` |
| `SMARTPREDICT_MODELS_DIR` | `deployment/bundle/models` | Directory containing `model_metadata.json` |
| `SMARTPREDICT_REPORTS_DIR` | `deployment/bundle/reports` | Directory containing report JSON files |

---

## 9. Testing & Verification Commands

```bash
# Run automated Node unit and server integration tests (25 tests)
npm test

# Type-check TypeScript client, server, and test sources
npm run lint

# Compile production React/Vite bundle into dist/
npm run build

# Dependency security audit (when bun is available)
bun audit
```

---

## 10. Security Architecture

- **Zero Browser Secrets:** `SMARTPREDICT_API_KEY` is read strictly on the server and scrubbed (including verbatim configured key occurrences, `X-API-Key`, `Bearer`, and URL credentials) from error strings; verified clean against compiled `dist/assets/*.js`.
- **Fail-Closed Auth & Zero Fake Scoring:** `.env.example` sets `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`. In `production`, both `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true` and `SMARTPREDICT_ALLOW_LOCAL_UPSTREAM=true` are ignored. All predictions route strictly to the authenticated upstream FastAPI XGBoost backend—no synthetic or fallback churn scoring exists in Node.js.
- **SSRF Prevention:** `validateUpstreamBaseUrl` blocks loopback (`localhost`, `127.0.0.0/8`, `::1`), RFC1918 private subnets, IPv4-mapped IPv6 variants (`::ffff:*` in dotted and hex notation), CGNAT, cloud link-local metadata (`169.254.0.0/16`), multicast/reserved ranges, `.local`/`.internal` hostnames, embedded credentials, query parameters/fragments, and plain `http://` unless explicitly enabled in non-production.
- **Strict CORS & Security Headers:** Same-origin and explicit `SMARTPREDICT_ALLOWED_ORIGINS` allowlist (wildcards ignored; untrusted `Origin` headers on `OPTIONS` preflight and mutating `POST`/`PUT`/`PATCH`/`DELETE` requests return `403`). Every API response sets `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cross-Origin-Opener-Policy: same-origin`, `Permissions-Policy`, `Cache-Control: no-store`, and disables `X-Powered-By`.
- **Bounded Rate Limiting & Stream Caps:** Sliding-window per-IP rate limiting (`120/min` general, `30/min` predict, `10,000` key cap) with `2 MB` upstream response size cap and `1 MB` JSON body cap.
- **Safe CSV Handling & Export:** Rejects non-`.csv` uploads, invalid MIME types, empty files, files `> 25 MiB`, and datasets `> 50,000` rows; stops remaining batch chunks immediately on fatal upstream auth errors (`401`/`403`/`api_key_not_configured`); prefixes leading `=`, `+`, `-`, `@`, `\t`, and `\r` characters in exported CSV cells to mitigate spreadsheet formula injection.

---

## 11. Deployment Readiness

- **Web App Runtime (Verified Ready for Config Injection):**
  - Run `npm run build` followed by `npm start` (`NODE_ENV=production tsx server.ts`).
  - `server.ts` serves `dist/` via `express.static` and Express 5 middleware SPA fallback, returning JSON `404` for unknown `/dashboard-api/*` and `/api/v1/*` paths.
  - Set `SMARTPREDICT_ENVIRONMENT=production` and inject `SMARTPREDICT_API_KEY` via your hosting provider's secret manager.
- **Note on Legacy Container Files:** `Dockerfile` and `docker-compose.yml` in the root describe the **separately hosted Python/FastAPI service** (which builds `src/smartpredict/` with `requirements-runtime.txt`), not this Node.js BFF server.

---

## 12. Model & System Limitations

1. **Historical single-source dataset:** Trained on `7,043` rows from IBM Telco Customer Churn; no temporal split, external validation set, or production drift monitoring is present.
2. **No statistical margin over Logistic Regression:** Validation ROC-AUC for XGBoost (`0.8459`) vs. Logistic Regression (`0.8453`) had a paired bootstrap 95% CI spanning zero; Logistic Regression achieved higher validation F1 (`0.6182` vs. `0.5880`).
3. **Unverified probability calibration:** No post-hoc calibrator was fitted; `0.46` reflects historical validation weighting rather than validated business cost parameters.
4. **Live authenticated inference blocked locally:** Without `SMARTPREDICT_API_KEY` configured in the runtime environment, live scoring against `https://customer-churn-prediction-4lza.onrender.com/api/v1/predict` cannot be completed.
5. **In-memory rate limiting:** Single-instance `Map` limiter resets on restart and is not shared across horizontal replicas without an external store.

---

## 13. Project Phase History

- **C1–C10 (Upstream ML & Python Repo):** Data contract, deterministic splitting, preprocessing pipeline, model comparison, validation-only Optuna tuning, locked XGBoost (`45` features, threshold `0.46`), SHAP explainability, FastAPI API, and Streamlit prototype (`src/smartpredict/`, `dashboard/`, `scripts/`, `tests/`).
- **C11.1 (API Reliability Integration):** Adapted dashboard to Node.js 22 + Express BFF + React/Vite with server-side `X-API-Key` isolation, GET retries, duplicate-POST guard, API Status diagnostics, cold-start alerts, and local bundle fallback.
- **C12 & Final Release Pass (Hardening, Release Candidate QA & Documentation):** Fixed Express 5 production static serving crash, removed residual synthetic scoring logic so all predictions route exclusively upstream, closed IPv4-mapped IPv6 SSRF vectors, blocked untrusted cross-origin mutating requests, tightened schema/prediction/batch/CSV validation and error scrubbing, expanded tests to 25/25, updated `README.md`, and produced `reports/c12/` and `reports/final_release/` release artifacts.
- **Workspace Integration:** Re-integrated the upstream Python ML package (`src/smartpredict/`), `scripts/`, Python `tests/`, `dashboard/`, `pyproject.toml`, `requirements*.txt`, and CI/report artifacts alongside the Node.js 22 + Express 5 + React application without altering the locked XGBoost bundle or `0.46` threshold.

---

## 14. Integrated Python ML Backend & Dual-Environment Setup

This repository combines two separate runtime components sharing `configs/` (`data.yaml`, `train.yaml`) and the locked model artifact contract (`deployment/bundle/`):

1. **Web Application (Node.js 22+ & React/Vite):** `server.ts`, `src/server/`, `src/client/`, `tests/*.test.ts` — runs on port `3000` (`npm run dev` / `npm start`) and proxies inference calls to FastAPI.
2. **ML & FastAPI Backend (Python 3.13+):** `src/smartpredict/`, `scripts/`, `dashboard/`, `tests/*.py` — handles data validation, feature preprocessing, model training, Optuna optimization, SHAP explainability, and FastAPI inference serving (`pyproject.toml`, `requirements.txt`, `requirements-runtime.txt`, `requirements-dev.txt`).

### Python Package Layout
- `src/smartpredict/core/`: exceptions, logging, repository paths, random seed control
- `src/smartpredict/config/`: YAML schema/loader and `SMARTPREDICT_*` settings
- `src/smartpredict/data/`: CSV ingestion, contract validation, stratified train/validation/test splitting
- `src/smartpredict/features/`: `ColumnTransformer` preprocessing (`build_preprocessor`, `prepare_features_frame`, `fit_transform_features`)
- `src/smartpredict/models/`: candidate factory, training service, inference (`predict_from_raw`), artifact serialization, contract checks
- `src/smartpredict/optimization/`: Optuna study lifecycle, cross-validation, search-space validation, threshold optimization
- `src/smartpredict/evaluation/` & `explainability/`: metrics, comparison reports, plots, SHAP TreeExplainer
- `src/smartpredict/api/` & `cli/`: FastAPI `/api/v1` service and CLI entry points (`prepare_data`, `train`, `optimize`, `explain`, `serve`)

### Missing Dataset Prerequisite
Raw and processed datasets are excluded from version control via `.gitignore`. **Training, optimization, and test-split evaluation require the IBM Telco Customer Churn CSV at:**

```text
data/raw/telco_customer_churn.csv
```

No synthetic or replacement dataset is generated by this repository. Without `data/raw/telco_customer_churn.csv`, full training (`train`), Optuna (`optimize`), and data-preparation (`prepare_data`) workflows cannot be executed locally.

### Python 3.13+ Installation & Execution

> **Runtime requirement:** `pyproject.toml` and `deployment/bundle/models/model_metadata.json` require **Python 3.13+** (`numpy==2.3.5`, `pandas==2.3.0`, `scikit-learn==1.9.1`, `xgboost==3.1.2`, `optuna==5.1.0`, `fastapi==0.165.0`). Environments running Python 3.11 without pinned dependencies cannot execute the ML or FastAPI runtime.

```bash
# Create a Python 3.13 virtual environment
python3.13 -m venv .venv
source .venv/bin/activate

# Install pinned runtime + dev/test dependencies and editable package
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps -e .

# Data preparation, training, optimization, explainability, and serving (requires data/raw/telco_customer_churn.csv for data/train/optimize)
python -m smartpredict.cli.prepare_data
python -m smartpredict.cli.train
python -m smartpredict.cli.optimize
python -m smartpredict.cli.explain
python -m smartpredict.cli.serve

# Run Python quality & test suites
python -m compileall -q src tests dashboard
python -m ruff check --no-cache .
python -m mypy --config-file pyproject.toml
python -m pytest -q -p no:cacheprovider
```

For additional reference documentation, see [Architecture](docs/architecture.md), [Model Evaluation](docs/model_evaluation.md), [API Reference](docs/api.md), [Dashboard Guide](docs/dashboard.md), and [Docker Packaging](docs/docker.md).

### Engineered Features (`src/smartpredict/features/preprocessor.py`)
When `features.engineered_features: true` is enabled in `configs/train.yaml`, `TelcoNumericFeatureEngineer` and `add_engineered_features` append five leakage-free, row-wise numeric features shared identically between training and inference (while existing 45-feature bundles in `deployment/bundle/` continue working unmodified via `remainder="drop"`):

| Feature | Definition | Business Meaning |
|---|---|---|
| `avg_monthly_charge` | `TotalCharges / tenure` (`0.0` when `tenure == 0`; training-median imputed when positive-tenure `TotalCharges` or `tenure` is missing) | Effective historical monthly spend per month of tenure, smoothing promotional fluctuations without division-by-zero errors |
| `active_services_count` | Count of active `"Yes"` add-ons (`PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) plus active `InternetService` (`DSL`/`Fiber optic`) | Measures customer ecosystem depth and switching friction (missing or unexpected categories safely count as `0`) |
| `is_month_to_month` | `1.0` when `Contract == "Month-to-month"`, else `0.0` | Highlights zero-lock-in contracts associated with higher short-term churn risk |
| `is_electronic_check` | `1.0` when `PaymentMethod == "Electronic check"`, else `0.0` | Captures manual payment friction relative to automated bank/card billing |
| `has_internet_service` | `1.0` when `InternetService` is `"DSL"` or `"Fiber optic"`, else `0.0` | Distinguishes internet-enabled accounts from voice-only subscribers |

### Class Imbalance Optimization (`scale_pos_weight`)
- `configs/train.yaml` (`optimization.search_space.xgboost.scale_pos_weight`) and `src/smartpredict/optimization/search_space.py` (`ALLOWED_SEARCH_PARAMETERS["xgboost"]`) expose `scale_pos_weight` across `[1.0, 4.0]` with step `0.25`.
- Optuna trials evaluate `scale_pos_weight` using stratified 5-fold CV on the training split only; optimized parameters remain candidate proposals and are **not** automatically promoted over the locked production bundle (`deployment/bundle/`).

### Diagnostic Error Analysis (`scripts/error_analysis.py`)
Run strictly diagnostic false-positive and false-negative inspection on an already-validated bundle and its persisted locked test split (`data/processed/test.csv`, verified against bundle metadata without tuning, threshold selection, or feature selection):

```bash
python scripts/error_analysis.py
# Optional explicit persisted test CSV or explicit raw reconstruction opt-in:
# python scripts/error_analysis.py --test-data data/processed/test.csv --output artifacts/reports/error_analysis.json
# python scripts/error_analysis.py --allow-reconstructed-split
```

If the persisted test split is missing, `scripts/error_analysis.py` fails by default rather than silently regenerating a split from raw data; `--allow-reconstructed-split` must be passed explicitly and labels the report as non-identical to the original locked test evaluation. The report exports counts, customer IDs, actual vs. predicted labels, predicted probabilities, and non-PII diagnostic feature breakdowns to `artifacts/reports/error_analysis.json`.

### Validating the Updated ML Pipeline
Once `data/raw/telco_customer_churn.csv` is supplied in a **Python 3.13+** environment with `requirements-dev.txt` installed:

```bash
python -m pytest -q -p no:cacheprovider
python -m smartpredict.cli.prepare_data
python -m smartpredict.cli.optimize
python -m smartpredict.cli.train --overwrite
python scripts/error_analysis.py
```

Compare validation and final isolated test metrics (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `average_precision`, `brier_score`, `log_loss`, and confusion matrix) against the locked baseline before promoting any candidate bundle.

---

## 15. License & Portfolio Notice

This repository is a portfolio and engineering demonstration project. **No open-source license is granted or inferred** unless explicitly added by the repository author.


