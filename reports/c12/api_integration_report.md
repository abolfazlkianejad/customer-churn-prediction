# C12 API Integration Report

**Target Production Service:** `https://customer-churn-prediction-4lza.onrender.com`  
**Model Contract:** XGBoost · 45 transformed features · threshold `0.46`  
**Date:** 2026-12-14  

## Summary Classification

| Integration Requirement | Status | Evidence |
|---|---|---|
| Public liveness verification (`GET /health/live`) | **PASS** | Live `curl` against Render returned HTTP `200` (`{"status":"ok"}`) |
| Unauthenticated rejection verification (`GET /api/v1/health`) | **PASS** | Live `curl` without `X-API-Key` returned HTTP `401` |
| BFF -> FastAPI header & timeout implementation (`X-API-Key`, 10s/45s) | **PASS** | Verified in `src/server/upstreamClient.ts` and `tests/upstreamClient.test.ts` (including live slow socket timeout test) |
| Safe GET retry (with backoff & `Retry-After`) vs. zero POST retry | **PASS** | Verified in `UpstreamApiClient` and client `apiClient` (`tests/upstreamClient.test.ts`, `tests/clientApi.test.ts`) |
| Single-flight duplicate POST guard | **PASS** | Client `apiClient.predict` and `predictBatch` reject concurrent in-flight calls with `duplicate_submission` |
| Strict contract validation (45 features, `0/1` labels, `[0,1]` probabilities) | **PASS** | `src/server/responseValidators.ts` and `src/client/api.ts` enforce `feature_names.length === feature_count`, binary labels, probability bounds, and `n_records` alignment |
| Server-side batch range validation (`>= 1` and `<= maxBatchRecords`) | **PASS** | Verified in `src/server/app.ts` `/dashboard-api/predict/batch` & `/api/v1/predict/batch` |
| Live authenticated `/api/v1/*` requests (`/health`, `/schema`, `/model/info`, `/predict`, `/predict/batch`) | **BLOCKED** | `SMARTPREDICT_API_KEY` is not configured in the workspace environment |

## Details & Contract Alignment

- **Schema & Metadata Parity:** Confirmed that `configs/data.yaml` (21 columns: `customerID`, 19 input features, optional `Churn`) and `deployment/bundle/models/model_metadata.json` (`xgboost`, `45` feature names, `decision_threshold: 0.46`) match the contract enforced by `validateModelInfoResponse` and `validatePredictionResponse`.
- **Transparent Fallback Boundary:** When `SMARTPREDICT_API_KEY` is missing or upstream `/api/v1/schema`, `/api/v1/limits`, and `/api/v1/model/info` fail, `/dashboard-api/*` returns bundled read-only data flagged with `data_source: "local_bundle_fallback"`. Prediction endpoints (`POST /dashboard-api/predict`, `POST /dashboard-api/predict/batch`) strictly fail closed (`503 api_key_not_configured` when key missing, or propagated `401`/`403`/`503`/`504` when upstream fails).
- **Cold-Start Diagnostics:** `/dashboard-api/diagnostics` inspects `/health/live` independently of `/api/v1/health`, capturing exact millisecond latency (`liveness_latency_ms`, `auth_latency_ms`) and setting `cold_start_suspected: true` whenever latency reaches `>= 5,000 ms`.
