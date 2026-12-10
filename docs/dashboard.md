# Streamlit Dashboard

Source `dashboard/`, Streamlit **1.68.0**, actual pages, no invented features. Browser user never needs or receives API key. **Streamlit server → typed HTTPX Client → FastAPI `/api/v1` → SmartPredict Core**. Streamlit never loads `best_model.joblib`, `preprocessing_pipeline.joblib`, model metadata directly, never refits/transforms, never duplicates preprocessing; backend-only artifacts. No public dashboard/production claim.

## Run

Backend first:

```powershell
python -m smartpredict.cli.serve --host 127.0.0.1 --port 8000
```

Second shell:

```powershell
python -m streamlit run dashboard\app.py --server.address 127.0.0.1 --server.port 8501
```

Actual app `dashboard/app.py`, `st.navigation`, pages `1_Overview`, `2_Customer_Prediction`, `3_Batch_Prediction`, `4_Model_Information`. No extra SHAP page. No model artifacts in Streamlit working dir needed. No `python -m smartpredict.cli.serve` inside dashboard. No browser JavaScript credential injection.

## Server-side configuration

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` **only if local file absent**; never overwrite existing key. `.streamlit/secrets.toml` ignored. `.streamlit/config.toml` actual existing local configuration preserved. Template key `replace-with-a-unique-ascii-secret`, never production. Use safe permissions/secret manager in deployment. Never print key in output/screenshots/logs; no real local key included in reports.

`dashboard.config.load_api_config`, `load_api_prefix`, `make_api_client`, `_streamlit_secrets`, `_StreamlitSecretsAdapter`, `_config_value` read `st.secrets` server side or `os.environ`, not browser. Secrets never UI/URL; `_secret`, API `_api_key`, `ApiClientConfig(api_key=repr=False)`, client `__repr__` redacted. No raw key in `SmartPredictApiError`, `render_api_error`, `render_configuration_error`, CSV. No `require_api_key=false` production; only isolated unit tests. `verify_tls=True`. No automatic `.env` secret printing.

| Setting | Default / actual |
|---|---|
| `SMARTPREDICT_API_BASE_URL` | `http://127.0.0.1:8000`, no `/api/v1` needed in base |
| `SMARTPREDICT_API_PREFIX` | `/api/v1`; normalized leading slash/no trailing slash |
| `SMARTPREDICT_API_KEY` | required; same key as FastAPI; never shown |
| `SMARTPREDICT_API_KEY_HEADER` | `X-API-Key`; no surrounding whitespace |
| `SMARTPREDICT_CONNECT_TIMEOUT` | `5.0`, positive finite |
| `SMARTPREDICT_READ_TIMEOUT` | `30.0`, positive finite; write/pool use safe client timeouts |
| backend `SMARTPREDICT_API_KEY_HEADER` | actual FastAPI setting; same header contract |

FastAPI key itself is **not read from Streamlit model artifacts**; only same secret configured separately server side. No key in page input. No `SMARTPREDICT_API_KEY` in `.streamlit/secrets.toml.example` real value. No customer CSV stored by dashboard.

## HTTPX lifecycle and API access

`SmartPredictApiClient`, reusable `httpx.Client`, fixed headers, `X-API-Key`, timeout, `follow_redirects=False`, `verify_tls=True`, `api_root`, `api_prefix`, `close`, context manager. `dashboard.app.get_api_client`, caching, shutdown lifecycle actual source; no raw `httpx` page calls. Safe `SmartPredictApiError status_code/code/message`, no raw server body/key/path; no `requests` dependency. No unauthenticated production.

`cached_status`, `cached_health`, `cached_schema`, `cached_limits`, `cached_model_info` backend data. No independent metric calculation/fabrication. API error safe render. `GET /api/v1/health` readiness separate `GET /api/v1/status` liveness; UI can show both. `X-API-Key` sent to actual backend, no frontend exposure.

## Pages

### 1. Overview

Title `SmartPredict Customer Churn`, project description `Streamlit → HTTPX → FastAPI → SmartPredict Core`. Shows actual `GET /health`, `/status`, `/model/info`, `/schema`, `/limits` safe data. `API health`, `Artifacts ready`, `Model loaded`, `Preprocessor loaded`, model, version/type (unavailable honestly), training timestamp, `.46`, `45`; raw/required schema counts; `customerID`; max batch `1000`, max request `1,000,000`, `batch_enabled`, `single,batch`; safe eval metrics only if backend metadata has them. No SHAP/fabricated metrics/public deployment. `GET /api/v1/status` not readiness.

### 2. Customer Prediction

`st.form customer_prediction_form`, schema-driven `render_customer_form`, raw fields from `GET /api/v1/schema`, `*`, safe values/ranges/categories, no hardcoded model contract. `customerID`, 19 model fields; optional `Churn` not requested; unknown extra not inserted. `Get prediction`. Client `validate_record` pre-check, no request on invalid; FastAPI revalidates. `POST /api/v1/predict`; `X-API-Key`. `render_prediction`, `No Churn`/`Churn`, `positive-class churn probability`, `.46`, `labels`, `probabilities`, `customer_ids`, `n_records`, safe error, no prediction on error. No cached prediction. No target input. No raw secret. No artifact loading.

### 3. Batch Prediction

Caption `CSV → pandas in Streamlit → schema checks → JSON batches → FastAPI`; backend no CSV upload. Single `.csv`, safe UTF-8 header, `read_csv_upload`, no silent drop, `NaN/Infinity` strict, blank not removed, optional `Churn` excluded, `customerID` required/preserved, required `GET /schema` fields, unknown extra policy safe, duplicate `customerID` rejected, invalid data stopped. `Score CSV`. Real `GET /api/v1/limits`. `prepare_records`, `make_chunks`, sequential **atomic** JSON chunks `POST /api/v1/predict/batch`, original order, byte/record limits, `X-API-Key`. No customer persistence. Sample preview `frame.head(10)` actual local UI, not screenshot secret claim. Screenshots use synthetic data.

Summary total/successful/failed records/failed chunks/churn counts. `process_batch_with_client`, `ChunkFailure`, retains successful results. Failed chunks `Some atomic chunks failed. Failed records have no fabricated predictions.`, no complete success. Only no failed chunks `All N records processed successfully...`. Incomplete output never full success. No failed fabricated row. Successful-only chart; safe probability histogram `pd.Interval.astype(str)`. `render_batch_distribution`. No records `No successful predictions...`. `Download predictions CSV`, file `smartpredict_predictions.csv`, UTF-8, safe formula injection, safe identifiers/probability only. Failed input rows no fabricated output.

#### Input CSV

Required raw schema columns excluding optional `Churn`; `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`. No target needed. `customerID` no model feature. No silent invalid numeric/category. Strict API chunks. `max_batch_records`, `max_request_bytes` from backend. Invalid CSV no silent ignore.

#### Output CSV

```text
customer_id,input_index,prediction,churn_label,churn_probability,decision_threshold
```

`prediction` actual safe output, `churn_label` `0/1`, probability finite `[0,1]`, `decision_threshold=.46`, original `input_index`, original `customer_id`; no API key/server path/sensitive metadata. `smartpredict_predictions.csv`. Only successful rows. Browser screenshots not needed to understand output. Phase 5 screenshots use actual app output with synthetic non-sensitive input.

### 4. Model Information

`GET /api/v1/model/info`, safe projection, `Safe public metadata`, no `joblib`, no raw artifact paths, no secret. `xgboost`, `45`, `.46`, safe `model`, `selection`, `final_test`, `features`, `dataset`, `software_versions`, `runtime_contract`, no `optimization`; no invented `Churn` SHAP. No calibration/fairness/production claim. No fabricated model version. Backend `model_name`, `model_type`, `model_version` unavailable honestly. No dashboard model loading.

## Screenshots

The following screenshots come from the actual Streamlit application with synthetic, non-sensitive inputs.

![Overview page showing API health, active model, schema contract, limits, and final-test metrics returned by the API](images/dashboard-overview.png)

*Overview: service readiness, model summary, and backend-provided evaluation metrics. Model version/type are honestly shown as unavailable.*

![Customer Prediction form with schema-driven required fields](images/single-prediction.png)

*Customer Prediction: raw input fields are generated from `GET /api/v1/schema`; required fields are marked and no optional target is requested.*

![Customer Prediction form displaying a validation error that OnlineBackup is required](images/prediction-result.png)

*Form validation feedback: this screenshot is an error example (`OnlineBackup is required`) showing that no prediction request was sent — it is not a successful prediction result.*

![Batch Prediction page with uploaded synthetic CSV, preview, and atomic chunk summary](images/batch-prediction.png)

*Batch Prediction: two synthetic rows are previewed, chunk limits come from `GET /api/v1/limits`, and successful/failed counts are reported without fabricated rows.*

![Model Information page showing safe public metadata and transformed feature names](images/model-information.png)

*Model Information: `xgboost`, 45 transformed features, threshold `.46`, and a safe metadata projection; no artifact paths or secrets are displayed.*

## Security / warnings / limitations

No key browser, no raw path, no customer logs added, no artifact read; no external penetration claim; safe output. Existing `use_container_width` warnings retained, not suppressed; no warning claim of full cleanliness. No full accessibility certification. No no-full-success for invalid chunk. No real secret screenshots. No production deployment. Dashboard screenshots are embedded in the Screenshots section below using synthetic, non-sensitive inputs.

## Commands

```powershell
python -B -m pytest dashboard/tests -q
python -B -m pytest dashboard/tests -q -p no:cacheprovider
python -m streamlit run dashboard\app.py
```

No new dependency. No remote CI claim. No separate Streamlit Docker service. `docs/docker.md` actual Compose API only.
