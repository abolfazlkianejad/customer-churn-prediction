# Final API Verification Report

**Production ML Backend:** `https://customer-churn-prediction-4lza.onrender.com`  
**Production Model Reference:** XGBoost · `45` transformed features · decision threshold `0.46`  
**Date:** 2026-12-14  

## Endpoint-by-Endpoint Verification Matrix

| Upstream Route | Express Proxy Route | Integration Status | Evidence |
|---|---|---|---|
| `GET /health/live` | `GET /dashboard-api/diagnostics` | **VERIFIED** | Direct `curl` to Render returned HTTP `200`; `UpstreamApiClient.live()` verified with mocked & socket HTTP tests |
| `GET /api/v1/health` (unauthenticated) | `GET /dashboard-api/health` | **VERIFIED** | Direct `curl` without `X-API-Key` returned HTTP `401`; missing local key returns `503 api_key_not_configured` |
| `GET /api/v1/health` (authenticated) | `GET /dashboard-api/health` | **BLOCKED** | Implemented (`X-API-Key` attached server-side, verified in unit tests); live verification blocked by absent `SMARTPREDICT_API_KEY` |
| `GET /api/v1/status` | `GET /dashboard-api/status` | **BLOCKED** (Live) / **IMPLEMENTED** | BFF route, validator, and retry logic verified in unit tests; live call requires `SMARTPREDICT_API_KEY` |
| `GET /api/v1/schema` | `GET /dashboard-api/schema` | **BLOCKED** (Live) / **VERIFIED** (Fallback) | Live auth call requires `SMARTPREDICT_API_KEY`; fallback cleanly serves `configs/data.yaml` schema marked `local_bundle_fallback` |
| `GET /api/v1/limits` | `GET /dashboard-api/limits` | **BLOCKED** (Live) / **VERIFIED** (Fallback) | Live auth call requires `SMARTPREDICT_API_KEY`; fallback serves configured limits (`1,000` records, `1,000,000` bytes) |
| `GET /api/v1/model/info` | `GET /dashboard-api/model/info` | **BLOCKED** (Live) / **VERIFIED** (Fallback) | Live auth call requires `SMARTPREDICT_API_KEY`; fallback serves sanitized `deployment/bundle` metadata (`xgboost`, `45` features, `0.46`) |
| `POST /api/v1/predict` | `POST /dashboard-api/predict` | **BLOCKED** (Live) / **VERIFIED** (Fail-Closed & Mocked) | Never retries `POST`; single-flight lock prevents duplicates; fails closed `503` without key; full mocked response verified |
| `POST /api/v1/predict/batch` | `POST /dashboard-api/predict/batch` | **BLOCKED** (Live) / **VERIFIED** (Fail-Closed & Mocked) | Atomic chunking, fatal auth short-circuit (`src/client/batch.ts`), object validation, zero retries on `POST` |

## Reliability Controls Verified

- **Timeouts & Cold Starts:** `UpstreamApiClient` enforces socket `connectTimeoutMs` (`10,000 ms`) and `readTimeoutMs` (`45,000 ms`), tested against a deliberately slow local HTTP server (`tests/upstreamClient.test.ts`).
- **GET-Only Retries:** Safe `GET` endpoints retry transient `429`/`502`/`503`/`504`/socket errors with exponential backoff and `Retry-After` capping; `401`, `403`, `500`, and all `POST` calls never retry.
- **No Fake Fallback Predictions:** Read-only metadata routes distinguish `production_api` vs. `local_bundle_fallback`, while prediction endpoints reject unconfigured or failing requests cleanly.
