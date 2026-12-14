# Streamlit Integration Audit

**Date:** 2026-12-04  
**Repository:** `C:\Users\BARTARCCC\Desktop\Customer Churn Prediction`  
**Branch / HEAD:** `main` / `c86b168`  
**Phase:** Read-only architectural audit for a future Streamlit demonstration dashboard  
**Status:** Audit complete. No implementation, refactor, or runtime change was performed.  
**Only file written in this phase:** this report.

> **Evidence rule:** every endpoint, schema, limit, and capability statement below was derived from the inspected source, configuration, and artifacts in this repository. No endpoint or capability is assumed to exist.
>
> **Runtime caveat:** Docker image build, Compose startup, container health, and in-container predictions remain **NOT VERIFIED** in this environment. GitHub Actions execution was not locally verifiable, and no external penetration test was performed.

---

## 0. Executive summary

The current FastAPI service is a small, well-guarded inference surface. It exposes health, single-record prediction, batch-record prediction, model information, and one undocumented lightweight status route. It already provides:

- strict raw-record validation against the trained dataset contract;
- fitted preprocessing loaded from the validated artifact bundle;
- positive-class probabilities and a locked decision threshold;
- structured, sanitized error responses;
- API-key authentication with a secure default;
- actual request-byte enforcement;
- artifact integrity and runtime-compatibility checks before deserialization.

The service is a good fit for Streamlit **as long as Streamlit remains a server-side HTTP client**. The main missing pieces for a professional dashboard are not prediction capabilities; they are **discovery and read-only presentation capabilities**:

1. The API does not expose the raw customer-input schema. OpenAPI describes `/predict` as a generic object, and `/model/info` returns transformed feature names, not the fields a form or CSV must contain.
2. The API does not expose its runtime limits (`max_batch_records`, `max_request_bytes`) to clients.
3. Batch CSV prediction must be implemented in the Streamlit client: the API accepts JSON only, has no multipart or CSV endpoint, and validates each batch atomically.
4. SHAP, model-comparison, final-test, calibration, and threshold-analysis data exist only as files or CLI workflows; no endpoint serves them.
5. Local SHAP is not suitable for per-request production use today: the runtime image intentionally excludes SHAP, the explanation service writes artifacts to disk, and local explanation JSON contains absolute filesystem paths.
6. Prediction latency is not returned by the API. A client can measure round-trip latency, but not server inference time.
7. The existing container healthcheck does not send the API key, so under the secure default it will receive `401` from `/health`. This is an existing deployment issue, not a Streamlit-only issue.

The recommended MVP is a server-side Streamlit app with three pages: **Overview**, **Single Customer Scoring**, and **Batch CSV Scoring**. It should talk only to FastAPI through one API-client module, use server-side secrets for the key, validate uploads before sending, and chunk batches to stay well inside the limits. Model-performance and explainability pages should follow after the API adds read-only report endpoints. Local SHAP should be a separate, deliberately scoped phase because it requires a runtime and API design change.

---

## 1. Existing API endpoint inventory

### 1.1 Application, prefix, and routing

- The app is created by `create_app()` in `src/smartpredict/api/app.py`.
- All project routes are mounted below `SMARTPREDICT_API_PREFIX` (default `/api/v1`).
- If the prefix is `/`, routes are mounted at the root.
- The FastAPI title is `SmartPredict Customer Churn API`; the declared API version is `0.1.0`.
- The app lifespan warms and validates the saved artifact bundle at startup. If loading fails, startup fails fast rather than serving a half-ready process.
- No CORS middleware is registered.
- No multipart/file-upload route exists.
- No explainability, report-serving, comparison, CSV, async-job, or history route exists.

### 1.2 Endpoint inventory

The table uses the default prefix `/api/v1`. The exact prefix is configurable.

| Method | Exact route | Request schema | Response schema | Authentication | Streamlit suitability |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/api/v1/health` | None | `HealthResponse` | Global API-key policy | **High.** Use for a readiness badge and a gate before scoring. Cache briefly; send the key. |
| `POST` | `/api/v1/predict` | One raw JSON customer object (`dict[str, Any]`) validated against `DatasetSpec` | `PredictionResponse` | Global API-key policy | **High.** Use for the single-customer form once the raw field schema is known. |
| `POST` | `/api/v1/predict/batch` | `BatchPredictionRequest`: `{"records": [ {...}, ... ]}` | `PredictionResponse` | Global API-key policy | **High with client work.** Streamlit must parse CSV, validate, chunk, and send JSON. |
| `GET` | `/api/v1/model/info` | None | `ModelInfoResponse` | Global API-key policy | **High.** Use for the model card, threshold, feature count, and selected metadata. |
| `GET` | `/api/v1/status` | None | `{"service": str, "checked_at": str}` | Global API-key policy | **Low.** Undocumented (`include_in_schema=False`); do not depend on it. Use `/health` for readiness. |
| `GET` | `/docs` | None | Swagger UI HTML | Global API-key policy | **Development only.** Not for embedding or runtime UI dependencies. |
| `GET` | `/redoc` | None | ReDoc HTML | Global API-key policy | **Development only.** Not for the dashboard. |
| `GET` | `/openapi.json` | None | OpenAPI document | Global API-key policy | **Build-time/development only.** The `/predict` request body is generic, so it is not a raw-schema substitute. |

### 1.3 Endpoint details

#### `GET /api/v1/health`

- **Request:** none.
- **Response model:** `HealthResponse` from `src/smartpredict/api/schemas.py`.
- **Fields:**

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | `"ok"` or `"degraded"` | Ready when both model and preprocessor are loaded. |
| `artifacts_ready` | `bool` | `model_loaded and preprocessor_loaded`. |
| `model_loaded` | `bool` | Model object is present. |
| `preprocessor_loaded` | `bool` | Preprocessor object is present. |
| `model_name` | `str` | Selected model name, e.g. `xgboost`. |

- **Authentication:** subject to the global middleware policy. With a configured key, a valid `X-API-Key` header is required.
- **Behavior and limits:**
  - The endpoint depends on `get_artifacts`; if artifact loading raises `ArtifactError`, the API returns `503` with `artifact_unavailable`.
  - The normal lifespan loads and validates artifacts before serving, so a running process normally reports `ok`.
  - The endpoint reflects in-process loaded objects. It does **not** re-run checksum verification or re-read the bundle on every call. If files change on disk after startup, health will not necessarily notice.
  - It does not expose runtime limits, API version, uptime, artifact age, or dependency checks.
- **Streamlit suitability:** good for a readiness badge. Use it before scoring and show a clear error when it fails. Do not use it as the only liveness check for a keyless probe.

#### `POST /api/v1/predict`

- **Request:** one raw JSON object. There is no dedicated Pydantic request model; FastAPI accepts `dict[str, Any]` and the domain validates it with `predict_from_raw()`.
- **Raw input contract:** the dataset contract in `configs/data.yaml` requires 20 raw input columns for inference:
  - **Identifier:** `customerID`
  - **Numeric:** `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`
  - **Categorical (15):** `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`
  - **Target:** `Churn` is not required for inference. If supplied, it is not used as a feature.
- **Validation behavior:**
  - Missing required columns → `400` `validation_failed`.
  - Missing categorical values → `400`; missing numeric values are warnings and are handled by the fitted imputer.
  - Numeric values outside configured ranges → `400`.
  - Categorical values outside the configured domain → `400`.
  - Duplicate `customerID` values → `400` (relevant mainly to batch).
  - Extra columns → warning, ignored by preprocessing.
  - Empty body or non-object body → `422` `validation_error`.
  - `customerID` is retained for response traceability and dropped before the estimator.
- **Response model:** `PredictionResponse`.
- **Authentication:** global policy; secure default requires `X-API-Key`.
- **Streamlit suitability:** high for a single-customer form. Build the form from an API-provided raw schema, not a hand-copied list of fields.

#### `POST /api/v1/predict/batch`

- **Request model:** `BatchPredictionRequest`:
  - `records: list[dict[str, Any]]`
  - `min_length=1`
  - No Pydantic maximum; the handler enforces `SMARTPREDICT_MAX_BATCH_RECORDS` after schema validation.
- **Runtime limits:**
  - `SMARTPREDICT_MAX_BATCH_RECORDS` default `1000`.
  - Request body ceiling `SMARTPREDICT_MAX_REQUEST_BYTES` default `1_000_000` bytes, enforced on actual received bytes by `RequestGuardsMiddleware`.
  - Over-limit record count raises `PredictionValidationError` → `400` `validation_failed`.
  - Empty `records` list → `422` `validation_error`.
- **Response model:** `PredictionResponse`, shared with single prediction.
- **Semantics:**
  - The entire batch is validated and predicted atomically. One invalid record can fail the whole request.
  - There is no per-record partial success, no streaming response, no async job ID, and no CSV/multipart parsing.
  - Duplicate `customerID` values across the batch are rejected.
  - The order of `labels`, `probabilities`, and `customer_ids` follows the input order.
- **Authentication:** global policy.
- **Streamlit suitability:** high after client-side CSV parsing, validation, chunking, and result merging. Do not send a raw uploaded file with `files=`; the API does not accept multipart.

#### `GET /api/v1/model/info`

- **Request:** none.
- **Response model:** `ModelInfoResponse`:

| Field | Type | Meaning |
| --- | --- | --- |
| `selected_model` | `str` | Selected model, e.g. `xgboost`. |
| `feature_count` | `int` | Number of transformed features, currently `45`. |
| `feature_names` | `list[str]` | Transformed feature names, not raw input columns. |
| `decision_threshold` | `float` | Locked positive-class threshold, currently `0.46`. |
| `metadata` | `dict[str, Any]` | Sanitized projection of model metadata. |

- **Metadata projection:** `_public_metadata()` includes only these top-level sections when present: `schema_version`, `artifact_bundle_schema_version`, `experiment`, `model`, `selection`, `dataset`, `data_sizes`, `features`, `final_test`, `decision_threshold`, `generalization`, `trained_at`, `software_versions`, and `runtime_contract`.
- **Dataset projection:** only `name`, `fingerprint_sha256`, `dimensions`, `target_column`, `positive_label`, and `negative_label` are returned.
- **Path sanitization:** path-like values are reduced to basenames, and path-like keys are recursively handled. This prevents direct exposure of server filesystem paths through this endpoint.
- **Authentication:** global policy.
- **Streamlit suitability:** high for a model card. The `metadata` field is free-form (`dict[str, Any]`), so the dashboard must tolerate missing or renamed sections. This endpoint does **not** provide the raw input schema, full comparison rankings, confusion matrix, calibration bins, full threshold grid, SHAP importance, or local explanations.

#### `GET /api/v1/status`

- **Request:** none.
- **Response:** `{"service": "smartpredict", "checked_at": "<ISO-8601 UTC>"}`.
- **Behavior:** lightweight timestamp; does not load or check artifacts.
- **Authentication:** global policy still applies.
- **Documentation:** excluded from OpenAPI with `include_in_schema=False`.
- **Streamlit suitability:** low. It is undocumented and not a readiness check. A dashboard should not depend on it. If a lightweight liveness check is needed, add a deliberately designed endpoint rather than relying on this one.

#### Framework endpoints

- `GET /docs`, `GET /redoc`, `GET /openapi.json` are FastAPI defaults at the application root, not under `/api/v1`.
- They are still behind the global API-key middleware.
- They are useful for development and contract inspection.
- They are not suitable as runtime dependencies for Streamlit, and the OpenAPI `/predict` request body is a generic object rather than a 20-column schema.

### 1.4 Authentication model

Authentication is implemented once, in `RequestGuardsMiddleware`, and applies to **all HTTP requests**, including `/health`, `/status`, `/docs`, and `/openapi.json`.

| Configuration | Behavior |
| --- | --- |
| `SMARTPREDICT_API_KEY` set, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false` (default) | Every request must send the key in `SMARTPREDICT_API_KEY_HEADER` (default `X-API-Key`). Missing or invalid → `401 unauthorized`. |
| `SMARTPREDICT_API_KEY` unset, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false` (default) | Every request is rejected with `401`; there is no open mode. |
| `SMARTPREDICT_API_KEY` unset, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true` | Open access. This is an explicit development/testing opt-in. |
| `SMARTPREDICT_ENVIRONMENT=production` | The key is required, must be ASCII, and `ALLOW_UNAUTHENTICATED=true` is rejected by settings validation. |

Other details:

- Comparison uses `hmac.compare_digest`.
- The header name is configurable, but the dashboard should use the default unless deployment overrides it.
- There are no scopes, roles, per-key quotas, or per-user attribution.
- There is no rate-limiting middleware in the inspected application.
- The existing container health probe (`src/smartpredict/deployment/healthcheck.py`) calls `/health` with `urlopen` and sends no key. Under the secure default, that probe receives `401` and reports failure. This is an existing deployment defect relevant to any dashboard health design.

### 1.5 Error response contract

All application errors use the envelope:

```json
{
  "detail": {
    "code": "machine_readable_code",
    "message": "sanitized human-readable message"
  }
}
```

`422` responses additionally include an `errors` list with `loc`, `msg`, and `type`. The middleware writes its own direct JSON responses for `401`, `413`, and invalid `Content-Length`, using the same envelope.

| HTTP | Code | Typical trigger | Dashboard handling |
| --- | --- | --- | --- |
| `400` | `validation_failed` | Raw-record validation, batch too large, invalid domain values, duplicate IDs | Show field/row guidance; do not retry unchanged. |
| `400` | `invalid_request` | Invalid `Content-Length` | Treat as a client/proxy bug; do not retry blindly. |
| `401` | `unauthorized` | Missing or invalid API key | Configuration error; check secrets immediately. |
| `404` | `not_found` | Unknown route | Bug or wrong base URL/prefix. |
| `405` | `method_not_allowed` | Wrong HTTP method | Bug. |
| `413` | `request_too_large` | Actual body bytes exceed the limit | Split the batch or reduce row size. |
| `415` | `unsupported_media_type` | Unsupported framework media type | Send JSON with `Content-Type: application/json`. |
| `422` | `validation_error` | Request schema/body parsing failure, including empty `records` | Fix the client payload; usually a client bug. |
| `500` | `internal_error` | Unexpected inference/configuration/feature failure; traceback is logged server-side but not returned | Show a generic server error; allow retry only if transient. |
| `503` | `artifact_unavailable` | Artifacts missing/unreadable after startup | Treat the model as unavailable; do not retry aggressively. |

Notes:

- `PredictionValidationError` is a subclass of `PredictionError` but is registered explicitly as a bad request, so record-contract failures are `400`.
- Other `PredictionError` cases (for example, non-validation inference failures) fall through to `SmartPredictError` and become `500`.
- `ExplainabilityError` is currently mapped to `400` by the application handler, even though a server-side SHAP failure is not a client request error. This should be corrected if an explainability endpoint is added.
- `bad_request` logs the domain exception text at `INFO`. In the inspected validation path, `ValidationReport.raise_if_invalid()` includes only error codes (not row examples), so the current prediction-validation logs do not appear to include customer IDs or categories. Future error-detail expansion should preserve that redaction.

### 1.6 Request and batch limits

| Control | Default | Source | Notes |
| --- | --- | --- | --- |
| Maximum request bytes | `1_000_000` | `SMARTPREDICT_MAX_REQUEST_BYTES` | Enforced against actual received bytes, including chunked bodies. |
| Maximum batch records | `1000` | `SMARTPREDICT_MAX_BATCH_RECORDS` | Enforced after request schema validation, before inference. |
| Per-record columns | 20 required raw inputs plus optional `Churn` | `configs/data.yaml` | Extra columns are warnings and are ignored. |
| Batch semantics | All-or-nothing | `predict_from_raw()` | No per-row partial success. |
| Response size control | None beyond request size | — | A batch response includes one label and probability per record. |

A practical dashboard should not aim for exactly 1000 records per request. Chunking to roughly 100–250 records keeps payloads comfortably below the body ceiling and gives useful progress feedback.

### 1.7 API configuration and environment variables

Existing API-relevant settings (all use the `SMARTPREDICT_` prefix):

| Variable | Default | Purpose |
| --- | --- | --- |
| `SMARTPREDICT_ENVIRONMENT` | `development` | Enables production auth rules. |
| `SMARTPREDICT_API_KEY` | unset | Required for authenticated access; required in production. |
| `SMARTPREDICT_API_KEY_HEADER` | `X-API-Key` | Header name used by clients. |
| `SMARTPREDICT_ALLOW_UNAUTHENTICATED` | `false` | Explicit dev/testing opt-in; forbidden in production. |
| `SMARTPREDICT_API_HOST` | `0.0.0.0` | Bind address. |
| `SMARTPREDICT_API_PORT` | `8000` | Bind port. |
| `SMARTPREDICT_API_PREFIX` | `/api/v1` | Route prefix. |
| `SMARTPREDICT_MAX_REQUEST_BYTES` | `1_000_000` | Request-body ceiling. |
| `SMARTPREDICT_MAX_BATCH_RECORDS` | `1000` | Batch record ceiling. |
| `SMARTPREDICT_HEALTHCHECK_URL` | derived | Optional probe URL override. |
| `SMARTPREDICT_HEALTHCHECK_TIMEOUT_SECONDS` | `3.0` | Probe timeout. |
| `SMARTPREDICT_CONFIGS_DIR` | `configs` | Configuration directory. |
| `SMARTPREDICT_ARTIFACTS_DIR` | `artifacts` | Artifact root. |
| `SMARTPREDICT_MODELS_DIR` | `<artifacts>/models` | Model bundle directory override. |
| `SMARTPREDICT_REPORTS_DIR` | `<artifacts>/reports` | Report directory override. |
| `SMARTPREDICT_LOG_LEVEL` | `INFO` | Log level. |
| `SMARTPREDICT_LOG_FORMAT` | `console` | `console` or `json`. |
| `SMARTPREDICT_LOG_TO_FILE` | `false` | File logging toggle. |
| `SMARTPREDICT_RANDOM_SEED` | `42` | Reproducibility seed. |

Proposed dashboard-only variables are listed in Section 8. They do not exist today.

---

## 2. Existing ML capabilities

### 2.1 Capability map

| Capability | Implemented in | Current exposure | Suitable for dashboard reuse? |
| --- | --- | --- | --- |
| Single-record prediction | `models/inference.py::predict_from_raw` | `POST /predict` | Yes. |
| Batch prediction | same function; DataFrame or list of dicts | `POST /predict/batch` | Yes, with client-side CSV parsing/chunking. |
| Input validation | `data/validation.py::validate_dataset` | Inside both prediction endpoints | Yes; no duplication needed. |
| Preprocessing | `features/preprocessor.py::prepare_features_frame` plus the fitted `ColumnTransformer` | Loaded artifact used by inference | Yes; dashboard must not reimplement it. |
| Decision threshold | `models/metadata.py::read_decision_threshold`, `models/inference.py` | Response field `threshold`; model info | Yes; display the returned labels/threshold. |
| Probability generation | `models/prediction.py::positive_probabilities` | Response field `probabilities` | Yes; may be `null` for models without probabilities. |
| SHAP explanations | `explainability/service.py`, `cli/explain.py` | CLI only; on-disk artifacts | Not directly; no API endpoint and runtime image excludes SHAP. |
| Model comparison | `evaluation/comparison.py` | On-disk `model_comparison.json` | Not directly; no API endpoint. |
| Final-test evaluation | `evaluation/final_test_report.py` | On-disk `final_test_report.json` | Not directly; no API endpoint. |
| Threshold analysis | `optimization/threshold.py` | On-disk `threshold_analysis.json` | Not directly; no API endpoint. |
| Artifact loading/validation | `models/loader.py`, `models/contract.py` | API startup and dependency | Yes; dashboard must not load joblib itself. |
| Model information | `api/routes/endpoints.py` | `GET /model/info` | Yes, with the limitations noted above. |
| Health/readiness | `api/routes/endpoints.py` | `GET /health` | Yes, with the key and healthcheck caveats. |

### 2.2 Prediction path

The inference path is:

1. Raw records arrive as one dict or a list of dicts.
2. `predict_from_raw()` converts them to a DataFrame.
3. `validate_dataset(..., require_target=False)` coerces declared types and validates columns, ranges, categories, missing values, and duplicate identifiers.
4. `report.raise_if_invalid()` raises `PredictionValidationError` for any error-severity finding.
5. `prepare_features_frame()` selects and coerces the declared numeric/categorical columns. The identifier and target are not used as features.
6. The fitted `ColumnTransformer` transforms the frame.
7. `generate_predictions()` produces model labels and positive-class probabilities.
8. If probabilities are available, labels are recomputed as `probability >= threshold`; otherwise the model's own labels are used.
9. An identifier-leak guard verifies that `customerID` did not enter the transformed feature names.
10. The API response includes labels, optional probabilities, transformed feature names, customer IDs, record count, and the applied threshold.

This path is exactly what the dashboard should call. The dashboard should not fit, transform, threshold, or predict locally.

### 2.3 Validation contract

The current dataset contract is:

- 7043 rows, 21 columns in the raw dataset.
- 20 required inference inputs including `customerID`; `Churn` is optional at inference.
- Numeric ranges:
  - `tenure`: `[0, 72]`
  - `MonthlyCharges`: `[0, 150]`
  - `TotalCharges`: `[0, 10000]`
- Allowed categories include:
  - `gender`: `Female`, `Male`
  - `SeniorCitizen`: `0`, `1`
  - `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`: `Yes`, `No`
  - `MultipleLines`: `Yes`, `No`, `No phone service`
  - `InternetService`: `DSL`, `Fiber optic`, `No`
  - `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`: `Yes`, `No`, `No internet service`
  - `Contract`: `Month-to-month`, `One year`, `Two year`
  - `PaymentMethod`: `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`
- Missing categorical values are errors.
- Blank numeric values are warnings and are handled by the fitted imputer.
- Unexpected columns are warnings and are ignored.
- Duplicate customer IDs are errors.
- An empty dataset is an error.
- Inference does not require the target column.

The dashboard may perform a client-side pre-check for UX, but the API remains authoritative. Client-side validation must not be described as replacing server validation.

### 2.4 Decision threshold and probabilities

- The saved threshold is read from `model_metadata.json` through `read_decision_threshold()`.
- Current live threshold: `0.46`, selected on the validation split by the configured weighted-score criterion.
- Baseline threshold: `0.5`.
- The threshold is applied server-side; the returned labels already reflect it.
- Probabilities are positive-class (churn) probabilities and are independent of the threshold.
- `probabilities` can be `null` if the estimator does not provide them or the positive class is absent. The current XGBoost bundle provides probabilities.
- The final-test report re-scores the already locked threshold on the isolated test split; no threshold or model selection uses test labels.

A dashboard should display the returned label and the locked threshold. If it offers an interactive threshold slider, that is a **what-if visualization**, not the official policy. Deriving labels from probabilities in the browser would duplicate decision logic; the cleaner future option is an explicit API threshold override with clear labelling, or no slider at all in the MVP.

### 2.5 Explainability

- SHAP is implemented in `src/smartpredict/explainability/service.py`.
- It is invoked by `python -m smartpredict.cli.explain`, not by an HTTP endpoint.
- It loads the validated model bundle directly and writes:
  - `artifacts/explainability/global_feature_importance.json`
  - `artifacts/explainability/global_summary_plot.png`
  - `artifacts/explainability/global_bar_plot.png`
  - `artifacts/explainability/local_explanations.json`
  - `artifacts/explainability/local_explanation_00.png` … `local_explanation_02.png`
- Current global artifact: 45 transformed features, 100 sampled validation rows, `shap_tree` method, base value `-1.032052755355835`.
- Current local artifact: 3 validation records. Local entries contain `customer_id`, `prediction_label`, `prediction_probability`, `base_value`, `local_plot`, and 45 feature contributions.
- `local_plot` values are absolute filesystem paths. They must be sanitized before any API exposure.
- The production runtime image (`requirements-runtime.txt`) intentionally excludes `shap`, `matplotlib`, `seaborn`, and optimization/notebook tooling. The current API image therefore cannot run SHAP-based endpoints without a runtime change.
- The explanation service writes files and has overwrite semantics. It is not a drop-in per-request in-memory explanation API.
- Global importance is model behavior on sampled validation rows; it is not causal evidence and not a final-test result.

### 2.6 Model comparison and evaluation reports

Existing on-disk reports:

| File | Contents | Currently exposed by API? |
| --- | --- | --- |
| `artifacts/reports/model_comparison.json` | Validation-only rankings, primary metric `roc_auc`, per-model metrics, training metadata | No |
| `artifacts/reports/final_test_report.json` | Locked threshold, threshold-dependent and independent test metrics, calibration bins, confusion matrix, classification report | No |
| `artifacts/reports/validation_report.json` | Validation findings, column profile, warnings/errors | No |
| `artifacts/reports/dataset_metadata.json` | Dataset dimensions, columns, dtypes, fingerprint | Partially via `/model/info` dataset projection |
| `artifacts/reports/split_metadata.json` | Split strategy, sizes, class counts, indices | No |
| `artifacts/optimization/threshold_analysis.json` | Threshold grid, selected/baseline metrics, constraints, eligibility | Partially via `/model/info` `decision_threshold` section |
| `artifacts/optimization/best_parameters.json` | Optimization result | No |

The API's `/model/info` metadata includes selected information, but not the full comparison rankings, confusion matrix, calibration bins, or full threshold grid. A dashboard that needs those views requires read-only report endpoints or a deliberate static-asset strategy.

### 2.7 Artifact loading and integrity

- There is a single validated loading boundary: `src/smartpredict/models/loader.py`.
- It validates metadata schema, runtime compatibility, required bundle files, and SHA-256 checksums before `joblib.load`.
- Required bundle labels: `best_model`, `preprocessor`, `metadata`, `comparison`, `final_test`.
- Checksums cover the model, preprocessor, comparison, and final-test files.
- The runtime contract requires matching Python major/minor and exact critical package versions (`numpy`, `pandas`, `scikit-learn`, `joblib`, `xgboost`).
- The API caches loaded artifacts per directory tuple with `lru_cache`, and the lifespan warms the cache at startup.
- Checksums are integrity/drift checks, not authenticity guarantees; there is no artifact signing.

The Streamlit app must never import `joblib`, `sklearn`, or the loader, and must never mount or read the model bundle. All inference goes through the API.

### 2.8 Current live model facts

| Fact | Value |
| --- | --- |
| Selected model | `xgboost` |
| Decision threshold | `0.46` |
| Raw input columns | 20 including `customerID`; target `Churn` optional |
| Model features before encoding | 19 (4 numeric + 15 categorical) |
| Transformed features | 45 |
| Train / validation / test rows | 4930 / 1056 / 1057 |
| Test ROC-AUC | `0.8376` |
| Test average precision | `0.6637` |
| Test accuracy | `0.7938` |
| Test precision | `0.6307` |
| Test recall | `0.5409` |
| Test F1 | `0.5824` |
| Test Brier score | `0.1375` |
| Test log loss | `0.4238` |
| Confusion matrix | `[[687, 89], [129, 152]]` (negative, positive) |
| Global SHAP sample | 100 validation rows |
| Local SHAP examples | 3 validation records |

These values are suitable for a model card, but the dashboard should show metric context (validation vs test, threshold, sample size) rather than bare numbers.

---

## 3. Missing backend capabilities

### 3.1 Summary

| Capability / gap | Current state | Classification | Recommendation |
| --- | --- | --- | --- |
| Raw input schema discovery | Missing. OpenAPI `/predict` body is generic; `/model/info` returns transformed features. | **Required for MVP** | Add a read-only `GET /model/schema` returning raw columns, types, ranges, allowed categories, identifier/target roles, and required/optional flags. |
| Runtime limit discovery | Missing from API responses; limits exist only as server settings. | **Required for MVP** | Expose `max_batch_records` and `max_request_bytes` via `/health`, `/model/info`, or a small `/model/limits` route. |
| CSV batch prediction | API accepts JSON only; no multipart/CSV endpoint. | **Required for MVP** (client-side) | Parse and validate CSV in Streamlit, chunk to JSON, call `/predict/batch`. A server-side CSV endpoint is optional later. |
| Global feature importance | On-disk JSON only. | **Required for advanced dashboard** | Add a sanitized `GET /reports/global-importance` endpoint. It is low effort because the artifact already exists. |
| Model comparison view | On-disk JSON only. | **Required for advanced dashboard** | Add `GET /reports/model-comparison` with typed ranking/metrics schema. |
| Final-test view | On-disk JSON only. | **Required for advanced dashboard** | Add `GET /reports/final-test` with metrics, confusion matrix, classification report, and calibration bins. |
| Threshold analysis view | On-disk JSON only; `/model/info` exposes only selected/baseline summaries. | **Required for advanced dashboard** | Add `GET /reports/threshold-analysis`; support schema `1.0` and `1.1`. |
| Local SHAP explanations | CLI/disk only; runtime image excludes SHAP; service writes files; paths in JSON. | **Required for advanced dashboard** | Refactor to an in-memory explanation function and add a `POST /explain` endpoint in a SHAP-capable runtime, or run a separate explainability service. Do not expose filesystem paths. |
| Prediction latency | Not returned by the API. | **Optional** | Measure round-trip time client-side for MVP; add `elapsed_ms` to the response only if server timing is required. |
| Health/readiness | `/health` exists and is suitable; container probe does not send the key. | **Required for MVP** (reuse) | Use `/health` with the key; fix `deployment/healthcheck.py` or provide a deliberately scoped liveness endpoint. |
| Per-record batch errors | Batch is all-or-nothing. | **Optional** | Client-side validation prevents most failures; a future partial-success response would improve large-batch UX. |
| Async batch jobs / progress | None. | **Optional** | Client-side chunking is enough for the current scale; add jobs only for very large files. |
| Prediction history / audit | None. | **Optional** | Requires persistence, privacy design, and retention policy; not appropriate for a first demo. |
| Rate limiting / dashboard auth | API has no rate limiting; dashboard would become an unauthenticated proxy if public. | **Optional** (but required for a public deployment) | Add dashboard auth or network restriction and reverse-proxy rate limiting before exposing publicly. |
| Request IDs / correlation IDs | None. | **Optional** | Add `X-Request-ID` and include it in errors/logs for supportability. |
| CORS | No CORS middleware. | **Not needed** | Keep all API calls server-side; do not move them into browser JavaScript. |

### 3.2 Required for MVP

1. **Raw schema endpoint.** Without it, the Streamlit form and CSV validator must hardcode 20 columns, types, ranges, and categories. That duplicates `configs/data.yaml`, drifts silently, and violates the "single source of truth" spirit even if it does not duplicate preprocessing. The endpoint should be read-only and derived from the loaded `DatasetSpec` already available to the API.
2. **Limit metadata.** The dashboard must know the maximum batch size and request size to chunk safely. Relying on a separately configured mirror of `SMARTPREDICT_MAX_BATCH_RECORDS` is acceptable as a temporary fallback but is not robust.
3. **CSV pipeline in the client.** The API is not a file-upload service. Streamlit should read the uploaded CSV, validate headers and values, chunk rows, call `/predict/batch`, merge results, and offer a downloadable scored CSV.
4. **Health gate and error mapping.** The dashboard must distinguish unreachable API, bad key, invalid data, oversized request, unavailable model, and server fault.
5. **Server-side key handling.** The key must never reach the browser, URL, logs, or page source.

### 3.3 Required for advanced dashboard

1. **Global feature importance endpoint.** Serve the existing JSON with a typed response and no filesystem paths. A bar chart of mean absolute SHAP values is a strong portfolio view.
2. **Model comparison endpoint.** Serve validation-only rankings and metrics for a comparison table/chart. State clearly that selection used validation data.
3. **Final-test endpoint.** Serve the locked test metrics, confusion matrix, classification report, and calibration bins. State clearly that the test split was untouched during selection.
4. **Threshold-analysis endpoint.** Serve the full threshold grid and selected/baseline points so the dashboard can show the precision/recall/F1 trade-off. Support the legacy `1.0` schema and the current `1.1` schema.
5. **Local SHAP endpoint or service.** Explain an uploaded or selected customer. This requires:
   - SHAP installed in the serving runtime, or a separate explainability service;
   - an in-memory explanation function that does not write to disk;
   - strict row limits and timeouts;
   - sanitized feature contributions and no absolute `local_plot` paths;
   - a clear "model behavior, not causality" disclaimer.
6. **Optional server-side timing.** If the dashboard must show true server inference latency rather than client round-trip time, add a bounded `elapsed_ms` field or response header.

### 3.4 Optional improvements

- Async batch job endpoint with job ID, progress, cancellation, and result download for very large files.
- Partial-success batch response with per-record error details.
- Request IDs and structured audit logs.
- Rate limiting and per-key quotas.
- Prediction history with explicit retention/privacy controls.
- Drift monitoring and data-quality dashboards.
- Multi-model comparison or model-version switching endpoint.
- PDF/PNG export of a model card.
- ROC/PR curve arrays if the dashboard needs those charts; current reports contain metrics and calibration bins but not full curve points.

### 3.5 Special-attention assessment

| Area | Finding |
| --- | --- |
| Batch CSV prediction | Not a server capability. JSON batch exists and is suitable after client-side parsing/chunking. There is no partial success, so client validation matters. |
| Local SHAP explanations | Not available over HTTP. Artifacts exist for 3 validation rows only. Production image excludes SHAP. Requires a deliberate advanced-phase design. |
| Global feature importance | Artifact exists and is ready to serve, but there is no endpoint. Low-effort, high-value advanced addition. |
| Model metadata | `/model/info` provides selected model, threshold, transformed features, and sanitized metadata. It lacks raw schema, full comparison, confusion matrix, calibration, and global importance. |
| Prediction latency | Not returned. Client-side round-trip measurement is the MVP approach. Server-side timing is optional. |
| API health and readiness | `/health` exists and is meaningful after startup. It requires auth and does not re-check disk. The existing container healthcheck does not send the key and will fail under the secure default. |

---

## 4. Recommended integration architecture

### 4.1 Target flow

```text
Browser
  │  HTTPS / Streamlit session
  ▼
Streamlit server (dashboard container)
  │  httpx.Client
  │  X-API-Key from server-side secrets
  │  connect/read timeouts, bounded retries on safe GETs
  ▼
FastAPI (API container)
  │  RequestGuardsMiddleware → auth + body limit
  │  validate_dataset → prepare_features_frame
  │  fitted preprocessor → model → probabilities → threshold
  ▼
SmartPredict core artifacts
```

The browser never calls FastAPI directly. The dashboard never imports or loads model artifacts.

### 4.2 Hard boundaries

The Streamlit application must **not**:

- load `best_model.joblib` or `preprocessing_pipeline.joblib`;
- import `smartpredict.models`, `smartpredict.features`, `smartpredict.data.validation`, or `joblib`;
- read `artifacts/models`, `artifacts/reports`, `artifacts/explainability`, or `artifacts/optimization` from disk;
- reproduce imputation, encoding, scaling, feature selection, probability generation, or thresholding;
- call the API without the configured key when auth is enabled;
- pass the API key to the browser, a URL query string, a downloadable file, or a log line;
- mount the model bundle into the dashboard container.

The dashboard **may**:

- call the API with `httpx`;
- mirror small, dependency-free response DTOs in `dashboard/contracts.py`;
- perform client-side type/domain checks purely as a UX pre-check;
- display returned labels, probabilities, threshold, metrics, and report data;
- generate charts from API JSON using Streamlit-native charts or an optional chart library.

### 4.3 Recommended directory structure

Keep the existing project structure unchanged and add a top-level `dashboard/` application. This avoids polluting `src/smartpredict` with UI code and keeps the API package deployable without Streamlit.

```text
dashboard/
  app.py                      # Streamlit entrypoint and navigation
  config.py                   # env/secrets resolution, base URL, prefix, timeouts, limits
  api_client.py               # the only module that knows HTTP
  contracts.py                # small response DTOs / TypedDicts / validation models
  csv_validation.py           # CSV parsing, header/value checks, chunking
  formatting.py               # labels, percentages, risk bands, safe CSV export
  charts.py                   # chart builders from API/report payloads
  pages/
    1_Overview.py
    2_Single_Customer.py
    3_Batch_Scoring.py
    4_Model_Performance.py    # advanced phase
    5_Explainability.py       # advanced phase
  components/
    status.py                 # health badge and error panels
    tables.py                 # result/error tables
  assets/
    README.md                 # optional static dashboard assets
```

Recommended support files outside `dashboard/`:

```text
.streamlit/
  config.toml                 # server settings, usage stats off, theme
  secrets.toml.example        # documented example; real secrets.toml is ignored
tests/dashboard/
  conftest.py
  test_api_client.py
  test_csv_validation.py
  test_app_smoke.py
Dockerfile.dashboard
requirements-dashboard.txt    # or a pyproject optional extra
```

If the project prefers not to add a second dependency file, add a `dashboard` optional-dependency group in `pyproject.toml` and install it in the dashboard image/CI. Keep Streamlit out of the API runtime image.

### 4.4 API client responsibilities

A single `SmartPredictClient` should own:

- base URL and prefix joining;
- `X-API-Key` injection from server-side configuration;
- TLS verification;
- connect/read/write/pool timeouts;
- safe GET retries (health, model info, reports);
- no blind POST retries;
- response status and JSON parsing;
- normalization into `ApiError(status, code, message, errors)`;
- typed methods:
  - `health() -> HealthResponse`
  - `model_info() -> ModelInfoResponse`
  - `predict(record: dict) -> PredictionResponse`
  - `predict_batch(records: list[dict]) -> PredictionResponse`
  - future: `model_schema()`, `global_importance()`, `model_comparison()`, `final_test()`, `threshold_analysis()`, `explain(records)`

Implementation notes:

- Use `httpx.Client` and reuse it via `st.cache_resource`; do not create a new client per interaction.
- Set `follow_redirects=False` and `verify=True` unless deployment explicitly requires otherwise.
- Never log request headers, the key, full request bodies, or full response bodies.
- Parse JSON defensively; a proxy or load balancer may return HTML on failure.
- Do not use `requests` unless the project deliberately adds it; `httpx` is already the inspected HTTP client dependency in the development extras.

### 4.5 Data flow for single and batch scoring

**Single customer:**

1. Load health and model info (cached briefly).
2. Build the form from the raw schema endpoint (or a temporary local fallback only if the endpoint is not yet available).
3. Submit one record to `/predict`.
4. Display label (`Churn` / `No churn`), probability, threshold, and model name.
5. Optionally, in the advanced phase, request a local explanation and render the top contributions.

**Batch CSV:**

1. Accept an upload with `.csv` extension and a size cap.
2. Read with UTF-8/UTF-8-SIG, comma delimiter, header row.
3. Validate required columns against the API-provided schema, not a hardcoded list.
4. Validate types, numeric ranges, categories, missing values, and duplicate `customerID`s.
5. Show a preview and a validation summary; require explicit confirmation before scoring.
6. Chunk rows (recommended 100–250) and call `/predict/batch` sequentially or with very limited concurrency.
7. Merge labels, probabilities, customer IDs, and the returned threshold while preserving input order.
8. Show a results table, summary counts, probability distribution, and a download button.
9. Provide an error report for invalid rows; never silently drop rows.

Client-side validation is a UX pre-check. The API still validates the entire batch and may reject it. If the API rejects a chunk, the dashboard should show the API error and the chunk boundaries, not a generic failure.

### 4.6 Timeout, retry, and error policy

Recommended starting policy:

| Operation | Timeout | Retry |
| --- | --- | --- |
| Health | connect 3–5 s, read 5 s | One retry on connection/timeout only. |
| Model info / schema / reports | connect 3–5 s, read 10–15 s | One or two retries on connection/5xx for GET. |
| Single predict | connect 5 s, read 15–30 s | No automatic retry on 4xx; one retry only on a connection failure, with a clear UI message. |
| Batch chunk | connect 5 s, read 30–60 s | No retry on 4xx/413/422; retry a failed chunk only after user confirmation or on a connection error. |

The dashboard should surface:

- `401`: fix the server-side key configuration; do not ask the user to type a key.
- `413`: reduce chunk size.
- `422`: client payload bug.
- `400`: data validation problem; show the API message and row/chunk context.
- `503`: model unavailable; show a degraded state.
- `500`: generic server fault; offer a retry without exposing tracebacks.
- timeout/connection error: API unreachable or slow; show the endpoint and a retry action.

### 4.7 Caching and session state

- Use `st.cache_resource` for the `httpx.Client` and a stateless client wrapper.
- Use `st.cache_data(ttl=...)` only for non-sensitive, read-only data: health, model info, schema, reports.
- Do **not** cache raw uploaded customer records or prediction results in a shared cache.
- Keep uploaded data in `st.session_state` only for the current session; provide a clear/reset action.
- Avoid putting customer records in global variables or module-level caches.
- If a downloaded file is generated, build it in memory and do not persist it on the server.

---

## 5. Proposed dashboard pages

| Page | MVP or advanced | Purpose | API dependencies | Key UX and security notes |
| --- | --- | --- | --- | --- |
| **Overview / Model Card** | MVP | Show API health, selected model, threshold, feature count, dataset dimensions, and key test/validation metrics. | `/health`, `/model/info`; optional global-importance endpoint | Cache briefly; show metric context and disclaimers; no raw artifacts. |
| **Single Customer Scoring** | MVP | Enter one customer, submit, and show churn probability and label. | `/predict`; raw schema endpoint | Build fields from API schema; validate client-side; display returned threshold; no client-side rethresholding. |
| **Batch CSV Scoring** | MVP | Upload CSV, validate, score in chunks, inspect results, download scored CSV. | `/predict/batch`; raw schema/limits endpoints | Size/row caps; duplicate-ID checks; all-or-nothing chunk handling; safe CSV export; no persistence. |
| **Model Performance** | Advanced | Compare candidate models, show final-test metrics, confusion matrix, calibration, and threshold trade-offs. | `/reports/model-comparison`, `/reports/final-test`, `/reports/threshold-analysis` | Clearly label validation vs test; explain that model/threshold selection did not use test labels. |
| **Explainability** | Advanced | Show global feature importance and, if supported, local SHAP for a selected/uploaded customer. | `/reports/global-importance`, future `/explain` | Global chart is low risk; local explanations require SHAP runtime, row limits, path sanitization, and a "not causal" disclaimer. |
| **System & Methodology** | Optional | Document API version, architecture, data handling, limitations, and operational status. | `/health`, `/model/info` | Strong place for privacy notice, retention statement, and demo limitations. |

A concise MVP is the first three pages. The performance and explainability pages are the natural second release because they need read-only report endpoints. The system/methodology page can be folded into Overview if the team prefers fewer pages.

---

## 6. Security and reliability

### 6.1 API key handling

- Store the key in **Streamlit server-side secrets** (`.streamlit/secrets.toml` or a deployment secret manager), not in source, not in a committed `.env`, and not in the browser.
- Read it in `dashboard/config.py` via `st.secrets` with an environment-variable fallback for container deployments.
- Never render it with `st.write`, `st.text`, `st.code`, or an exception message.
- Never put it in a URL, query parameter, local storage, cookie, or downloadable file.
- Use a dedicated key for the dashboard if the API supports only one key; rotate it independently of other clients.
- Keep TLS verification on. If the demo uses a self-signed certificate, use an explicitly configured CA bundle rather than disabling verification globally.
- The dashboard itself should be authenticated or network-restricted before public exposure. The API key protects the API from the dashboard, but it does not prevent an anonymous visitor from using the dashboard as a prediction proxy.
- The key comparison in the API is constant-time, which is good. The dashboard must not weaken that by logging or echoing the key.

### 6.2 File upload validation

Validate at multiple layers:

1. **File level:** extension `.csv`, size cap (for example 5–10 MB), non-empty, readable as text.
2. **Encoding/delimiter:** UTF-8 or UTF-8-SIG; comma delimiter; reject binary or malformed content.
3. **Header level:** required columns from the API schema; allow the optional target column; warn on unexpected columns; reject duplicate headers.
4. **Row level:** non-empty rows; parseable numeric values; numeric ranges; allowed categorical values; no missing categorical values; unique `customerID`s.
5. **Volume level:** row cap and chunk cap; reject or truncate only with explicit user consent.
6. **Export level:** prevent CSV formula injection when writing results. Cells beginning with `=`, `+`, `-`, or `@` should be escaped or prefixed so spreadsheet software does not execute them.

Do not rely on MIME type alone; it is client-supplied and unreliable. Do not execute or evaluate uploaded content. Do not write the upload to a shared location.

### 6.3 Maximum batch size and request limits

- Do not send the API's theoretical maximum by default. Chunk to roughly 100–250 rows.
- Enforce a client-side row cap before any API call.
- Estimate request size and leave headroom under `SMARTPREDICT_MAX_REQUEST_BYTES`; the API enforces actual bytes and may return `413`.
- Limit concurrent chunk requests (for example 2–3) to avoid overloading a single CPU-bound API worker.
- Show progress per chunk and preserve row order when merging.
- If the API exposes limits in a future endpoint, read them at runtime; otherwise keep a clearly documented dashboard default and a configuration override.

### 6.4 Request timeout and retry handling

- Use explicit `httpx.Timeout` values; never rely on an infinite default.
- Distinguish connection, read, write, and pool timeouts in user-facing messages.
- Retry only idempotent GETs on transient failures; do not blindly retry POSTs.
- If a batch chunk fails after a timeout, do not automatically resend it without making the retry visible to the user. The API is stateless, but duplicate UI results and confusing progress are still possible.
- Show the failed chunk range and allow a targeted retry.

### 6.5 API error handling

- Parse the structured error envelope; do not display raw HTML or tracebacks.
- Map `code` values to actionable messages.
- Treat `401` as a deployment/configuration error, not a user input error.
- Treat `400` as a data issue and show the API message plus chunk/row context.
- Treat `413` as a chunk-size issue.
- Treat `422` as a client bug and log only non-sensitive metadata.
- Treat `503` as a model-unavailable state and avoid rapid retries.
- Treat `500` as a server fault and offer a bounded retry.
- Do not log full request records, response bodies, or the key. Log status, endpoint, duration, row count, and a correlation ID if available.

### 6.6 Avoiding sensitive-information exposure

- Customer IDs, demographics, tenure, and charges are potentially sensitive. Treat uploaded records as confidential.
- Do not write raw records to logs, local files, browser storage, or shared caches.
- Do not display full API error examples if they contain customer IDs or values in a shared screen; show a concise message and a controlled details expander.
- The API sanitizes filesystem paths in `/model/info`, but `local_explanations.json` currently contains absolute `local_plot` paths. Any future explanation endpoint must remove or basename those paths.
- The API's `bad_request` handler logs domain exception text. The current validation path includes only error codes in that text, but future error-detail changes should continue to redact row examples from public error details and logs.
- Avoid exposing the Swagger/ReDoc UI publicly; it requires the key today, but it is still an unnecessary surface for a demo.
- Disable Streamlit usage telemetry in `.streamlit/config.toml` if the deployment policy requires it.
- Do not include real customer data in a public portfolio demo; use synthetic or sample rows and state that clearly.

### 6.7 Safe handling of uploaded customer data

- Process in memory; do not persist uploads by default.
- If temporary files are unavoidable, use a private temporary directory, restrictive permissions, and guaranteed cleanup.
- Do not send uploaded data to third-party analytics, error trackers, or LLM services.
- Keep the API and dashboard on a private network where possible; expose only the dashboard through a TLS reverse proxy.
- Add a short retention/privacy notice on the upload page.
- Provide a clear/reset control that removes the current session's data.
- Restrict access to the demo (SSO, basic auth behind a proxy, or an allowlist) if it uses anything beyond synthetic data.

### 6.8 Deployment and reliability

- Do not mount `artifacts/` into the dashboard container. Mount only what the dashboard needs: none of the model bundle, reports, or explainability files.
- Keep the API as the only component that reads artifacts. The current Compose file mounts models and reports read-only into the API; if report endpoints are added for explainability/threshold artifacts, add read-only mounts for those directories to the API only.
- Use separate containers for API and dashboard, with a private network and only the dashboard port exposed.
- Add a dashboard healthcheck; it should not depend on model artifacts.
- Fix the API container healthcheck to send the API key, or provide a deliberately designed unauthenticated liveness endpoint that reveals no sensitive data. The current `urlopen` probe sends no key and will fail under the secure default.
- Use non-root containers, read-only filesystems where possible, resource limits, and restart policies.
- Terminate TLS at a reverse proxy; the FastAPI app itself does not provide TLS.
- Add rate limiting at the proxy or gateway for public demos.
- Log enough to diagnose failures without logging customer data.

### 6.9 Existing API security and reliability observations

Positive:

- Secure-by-default auth with a production guard.
- Constant-time key comparison.
- Actual body-byte enforcement, including chunked bodies.
- Structured, sanitized error responses.
- No CORS middleware, which is appropriate for server-side clients.
- No file-upload parser, eliminating a large attack surface.
- Artifact runtime contract and checksum verification before deserialization.
- No raw model objects exposed through the API.

Gaps relevant to the dashboard:

- No rate limiting or per-key quotas.
- No request/correlation IDs.
- No unauthenticated liveness route, and the existing container probe is unauthenticated.
- No raw schema or limits endpoint.
- No typed report/explainability endpoints.
- Local explanation artifacts contain absolute paths.
- Validation error logs include error codes rather than row values in the inspected path.
- No server-side prediction timing.
- Docker runtime remains unverified in this environment.

---

## 7. Phased implementation plan

Keep each phase small, testable, and independently valuable. Do not combine the API contract additions, UI work, and SHAP runtime change into one change set.

### Phase 0 — Contract and scaffolding

**Goal:** establish the client boundary without touching the API behavior.

Deliverables:

- `dashboard/` skeleton with `app.py`, `config.py`, `api_client.py`, `contracts.py`.
- Server-side secret loading with a documented example and `.gitignore` protection.
- `httpx` client with auth, timeouts, TLS verification, and structured `ApiError`.
- Mocked HTTP tests covering success, `401`, `400`, `413`, `422`, `503`, timeout, and connection failure.
- Optional dashboard dependency group or requirements file.
- CI job or CI step for dashboard lint/type/test.

Exit criteria:

- The client can call a mock API and map every documented error.
- No secret is logged or rendered.
- No artifact access is introduced.
- Existing API tests remain unchanged and green.

### Phase 1 — MVP scoring

**Goal:** a working, secure demonstration for single and batch scoring.

Deliverables:

- Additive API `GET /model/schema` and limit exposure (via `/health`, `/model/info`, or `/model/limits`).
- `1_Overview.py`: health badge, model card, threshold, feature count, dataset dimensions, selected metrics.
- `2_Single_Customer.py`: schema-driven form, submit, result card, error handling.
- `3_Batch_Scoring.py`: CSV upload, validation preview, chunked batch calls, results table, summary charts, safe CSV download, error report.
- Client-side chunking and row/size caps.
- Tests for schema-driven form generation, CSV validation, chunk merging, and error paths.

Exit criteria:

- A user can score one record and a CSV end-to-end against the running API.
- A 1000-row CSV is processed in bounded chunks without exceeding server limits.
- The dashboard never reads artifacts or imports core ML code.
- All API errors are presented without tracebacks or secrets.

### Phase 2 — Model insights

**Goal:** add professional performance and global explainability views using read-only API endpoints.

Deliverables:

- `GET /reports/global-importance` with sanitized global SHAP payload.
- `GET /reports/model-comparison` with validation rankings and metrics.
- `GET /reports/final-test` with metrics, confusion matrix, classification report, and calibration bins.
- `GET /reports/threshold-analysis` supporting report schema `1.0` and `1.1`.
- Read-only Compose mounts for any newly served report directories, API only.
- `4_Model_Performance.py` and the global portion of `5_Explainability.py`.
- API tests for report schemas, path sanitization, and auth.

Exit criteria:

- All performance and global-importance charts are built from API responses.
- No report files are read directly by Streamlit.
- Report schemas are typed and validated.
- Validation-vs-test context and "not causal" disclaimers are visible.

### Phase 3 — Local explainability

**Goal:** explain individual predictions without compromising the serving boundary.

Deliverables:

- Refactor `explainability/service.py` to expose an in-memory explanation function for a bounded list of records.
- Add `POST /explain` in a SHAP-capable runtime, or a separate explainability service behind the API.
- Enforce row limits, timeouts, and concurrency limits.
- Remove or basename `local_plot` paths; return only contributions and metadata.
- Add a local explanation panel to the single-customer page and optionally to selected batch rows.
- Tests for explanation payload shape, limits, path sanitization, and failure behavior.

Exit criteria:

- One uploaded record can be explained within a bounded time.
- No filesystem paths or artifacts are exposed.
- The API error mapping treats explainability failures as server/unavailable, not client `400`.
- The production API image remains free of SHAP unless a deliberate separate explainability deployment is chosen.

### Phase 4 — Hardening and deployment

**Goal:** make the demo safe to expose and easy to operate.

Deliverables:

- Dashboard-level authentication or network restriction; reverse-proxy rate limiting.
- `Dockerfile.dashboard` and Compose service on a private network; only dashboard port exposed.
- TLS termination at the proxy.
- Correct API healthcheck with key, and a dashboard healthcheck.
- Non-root, read-only filesystem, resource limits.
- `.streamlit/config.toml` with telemetry policy and theme.
- CI for dashboard tests, lint, and type checks.
- README deployment and security documentation.
- Load test for a realistic batch size and concurrent sessions.

Exit criteria:

- `docker compose config` and static checks pass; runtime verification is recorded separately when a Docker daemon is available.
- The dashboard container has no artifacts mount.
- Healthchecks pass under the secure auth configuration.
- Secrets are provided by the deployment environment, not committed.

### Phase 5 — Optional enhancements

- Async batch jobs with progress and cancellation.
- Partial-success batch responses with per-record errors.
- Prediction history with explicit retention controls.
- Drift and data-quality monitoring.
- Multi-model or model-version switching.
- PDF/PNG model-card export.
- ROC/PR curve endpoints if those charts are required.

### Phase summary

| Phase | Scope | Main risk | Recommended duration |
| --- | --- | --- | --- |
| 0 | Client boundary and secrets | Over-engineering the client | 0.5–1 day |
| 1 | MVP scoring and schema/limits | Hardcoded schema drift | 2–3 days |
| 2 | Reports and global explainability | Report schema/path exposure | 2–3 days |
| 3 | Local SHAP | Runtime size, latency, path leakage | 3–5 days |
| 4 | Security/deployment hardening | Public proxy exposure | 2–3 days |
| 5 | Optional features | Scope creep | As needed |

---

## 8. Exact files that would need modification in future phases

### 8.1 New files

| File | Phase | Purpose |
| --- | --- | --- |
| `dashboard/app.py` | 0 | Streamlit entrypoint and navigation. |
| `dashboard/config.py` | 0 | Resolve API base URL, prefix, key, timeouts, upload caps, TLS settings. |
| `dashboard/api_client.py` | 0 | The only HTTP client; auth, timeouts, error mapping, typed methods. |
| `dashboard/contracts.py` | 0 | Small response DTOs or TypedDicts mirroring API responses. |
| `dashboard/csv_validation.py` | 1 | CSV parsing, header/value validation, duplicate-ID checks, chunking. |
| `dashboard/formatting.py` | 1 | Label/probability formatting, risk bands, safe CSV export. |
| `dashboard/charts.py` | 1 | Native/Plotly/Altair chart builders from API JSON. |
| `dashboard/pages/1_Overview.py` | 1 | Health and model card. |
| `dashboard/pages/2_Single_Customer.py` | 1 | Schema-driven single prediction. |
| `dashboard/pages/3_Batch_Scoring.py` | 1 | CSV upload, chunking, results, export. |
| `dashboard/pages/4_Model_Performance.py` | 2 | Comparison, test metrics, confusion, calibration, threshold views. |
| `dashboard/pages/5_Explainability.py` | 2/3 | Global importance and later local SHAP. |
| `dashboard/components/status.py` | 0/1 | Health badge and error panel. |
| `dashboard/components/tables.py` | 1 | Result and error tables. |
| `.streamlit/config.toml` | 0/4 | Streamlit server/theme/telemetry settings. |
| `.streamlit/secrets.toml.example` | 0 | Documented secret names; real file ignored. |
| `tests/dashboard/conftest.py` | 0 | Mock API fixtures. |
| `tests/dashboard/test_api_client.py` | 0 | Success/error/timeout/auth tests. |
| `tests/dashboard/test_csv_validation.py` | 1 | Upload validation and chunking tests. |
| `tests/dashboard/test_app_smoke.py` | 1 | Streamlit AppTest smoke tests. |
| `Dockerfile.dashboard` | 4 | Dashboard container image. |
| `requirements-dashboard.txt` | 0/4 | Pinned dashboard dependencies, or use a pyproject extra. |
| `.github/workflows/dashboard-ci.yml` | 0/4 | Optional separate dashboard CI; otherwise extend `ci.yml`. |
| `src/smartpredict/api/routes/reports.py` | 2 | Read-only report endpoints. |
| `src/smartpredict/api/routes/explain.py` | 3 | Local explanation endpoint, if not a separate service. |

### 8.2 Existing files

| File | Phase | Change |
| --- | --- | --- |
| `pyproject.toml` | 0 | Add a `dashboard` optional-dependency group (Streamlit, `httpx`, optional chart library); include dashboard paths in lint/type configuration if desired. |
| `.gitignore` | 0 | Ignore `.streamlit/secrets.toml` and any local dashboard secret files. |
| `.env.example` | 0/4 | Document proposed dashboard variables such as `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_PREFIX`, request timeout, upload cap, and TLS verification. Do not put a real key in the example. |
| `docker-compose.yml` | 2/4 | Add a `dashboard` service on a private network; mount no artifacts into it; add read-only report/explainability mounts to the API only if those endpoints are added. |
| `README.md` | 1/4 | Document dashboard setup, secrets, pages, deployment, and limitations. |
| `src/smartpredict/api/schemas.py` | 1/2/3 | Add `ModelSchemaResponse`, limit fields or `ModelLimitsResponse`, report responses, and explanation request/response models. |
| `src/smartpredict/api/routes/endpoints.py` | 1 | Add `GET /model/schema`; optionally extend `/health` or `/model/info` with limits. |
| `src/smartpredict/api/routes/__init__.py` | 2/3 | Include new report/explain routers if they are separate modules. |
| `src/smartpredict/api/app.py` | 2/3 | Register new routers; review exception mapping for report/explainability failures. |
| `src/smartpredict/api/errors.py` | 3 | If needed, map explainability failures to a server/unavailable code rather than the current generic `400` path. |
| `src/smartpredict/explainability/service.py` | 3 | Extract an in-memory explanation function; remove absolute plot paths from response payloads; avoid disk writes for API use. |
| `src/smartpredict/config/settings.py` | 2/3 | If needed, add explainability/optimization directory overrides, explanation row limits, and timeouts. |
| `src/smartpredict/deployment/healthcheck.py` | 4 | Send the configured API key (or use a deliberately unauthenticated liveness endpoint). |
| `tests/test_api/test_api.py` | 1/2/3 | Add schema/limits/report/explain endpoint tests. |
| `tests/test_api/test_api_security.py` | 1/2/3 | Add auth and error-mapping tests for new endpoints. |
| `.github/workflows/ci.yml` | 0/4 | Add dashboard install/lint/type/test steps if a separate workflow is not used. |
| `requirements-dev.txt` | 0 | Add only dashboard test helpers if they are not covered by the dashboard extra. |
| `requirements-runtime.txt` | 3 | Only if SHAP is deliberately added to the API image; the current recommendation is a separate explainability runtime instead. |
| `Dockerfile` | 3/4 | Only if adding an optional explainability target; do not bloat the default API image. |

### 8.3 Explicitly do not do

- Do not add `joblib`, `sklearn`, `shap`, or `smartpredict.models` imports to the Streamlit app.
- Do not mount `artifacts/models`, `artifacts/reports`, `artifacts/explainability`, or `artifacts/optimization` into the dashboard container.
- Do not copy `configs/data.yaml` into the dashboard as the long-term schema source; use the API endpoint.
- Do not add CORS just to let browser JavaScript call the API; keep the client server-side.
- Do not serve the existing `local_explanations.json` directly; it contains absolute paths and is scoped to validation records.
- Do not expose the API key in client-side HTML, query strings, logs, or downloaded files.

---

## 9. Findings summary

- **Existing API:** four documented routes plus one undocumented status route. Health, single prediction, batch prediction, and model information are present. No report, explainability, CSV, async-job, or history route exists.
- **Authentication:** every HTTP request is guarded by the API-key middleware. The secure default requires a key; production forbids the unauthenticated opt-in. The existing container healthcheck does not send the key and is therefore a deployment gap.
- **Prediction contract:** `/predict` accepts one raw JSON record validated against a 20-column dataset contract; `/predict/batch` accepts `{"records": [...]}` with a default 1000-record cap and a 1 MB body cap. There is no multipart/CSV support, no partial success, and no latency field.
- **ML capabilities:** validation, fitted preprocessing, probabilities, thresholding, artifact integrity checks, SHAP generation, model comparison, final-test reporting, and threshold analysis all exist. Only prediction/health/model-info are exposed over HTTP.
- **Biggest MVP gaps:** raw input schema discovery, limit discovery, and a client-side CSV pipeline. These can be addressed without changing the prediction core.
- **Biggest advanced gaps:** read-only report endpoints, global importance exposure, and a safe in-memory local SHAP design. Local SHAP must not be bolted onto the current runtime without addressing SHAP dependencies, disk writes, latency, and path exposure.
- **Recommended architecture:** top-level `dashboard/` with a single `httpx` API client, server-side secrets, schema-driven forms, client-side CSV validation/chunking, and no artifact access. Streamlit stays a presentation layer; FastAPI remains the only inference boundary.
- **Recommended sequence:** scaffolding and client tests → MVP scoring → report/global-importance endpoints → local SHAP → security/deployment hardening → optional enhancements.
- **Runtime caveat:** Docker runtime claims remain **NOT VERIFIED** in this environment.

**No source files were modified in this phase.** The only file written is `reports/production_readiness/streamlit_integration_audit.md`. All pre-existing uncommitted work was preserved; no reset, stash, checkout, or destructive Git operation was performed.
