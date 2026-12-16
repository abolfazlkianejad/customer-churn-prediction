# C11.1 — API Integration Audit Report

## 1. Initial Architecture Findings

Before C11.1 changes, the workspace ran as a Node.js 22 + Express + Vite + React + TypeScript application serving both the frontend SPA and local bundle-backed `/api/v1/*` endpoints:

- **No upstream integration:** `server.ts` did not forward requests to the production FastAPI service at `https://customer-churn-prediction-4lza.onrender.com`. All predictions, schema, limits, and model metadata were served from `deployment/bundle/` locally.
- **No timeout/retry resilience on client `src/client/api.ts`:** Client `fetch` calls had no `AbortController` timeouts, no bounded `GET` retry/backoff for Render cold starts or transient `502`/`503`/`504`/`429` responses, no malformed-JSON handling, and no response shape validation.
- **Duplicate `POST` submission vulnerability:** Concurrent form or batch clicks could fire duplicate prediction `POST` requests.
- **No live API diagnostics view:** There was no dedicated API Status page distinguishing public liveness (`/health/live`), Render cold-start latency, protected API key verification (`/api/v1/health`), or live vs. fallback data sources.
- **Silent local metadata display:** The Model Information and Overview pages did not distinguish whether data originated from the live production FastAPI service or the local `deployment/bundle` fallback.

## 2. Implemented BFF Proxy Architecture

To keep API credentials strictly server-side and preserve browser/CORS safety:

```text
React Frontend (/src/client/*)
    │  fetch('/dashboard-api/*') — no X-API-Key in browser JS
    ▼
Express BFF Proxy (/src/server/app.ts -> /dashboard-api/*)
    │  UpstreamApiClient (/src/server/upstreamClient.ts)
    │  Attaches X-API-Key server-side from process.env.SMARTPREDICT_API_KEY
    ▼
Production FastAPI (https://customer-churn-prediction-4lza.onrender.com)
    │  XGBoost production model (45 features, decision threshold 0.46)
```

- **Server-side credential isolation:** `SMARTPREDICT_API_KEY` is read exclusively in `src/server/config.ts` and attached inside `UpstreamApiClient` on protected endpoints (`/api/v1/health`, `/api/v1/status`, `/api/v1/schema`, `/api/v1/limits`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/batch`). It is never passed to React code, `VITE_*` variables, error responses, or console logs.
- **URL & configuration validation:** `validateUpstreamBaseUrl` in `src/server/config.ts` rejects empty strings, non-`http:`/`https:` schemes, invalid URLs, and URLs containing embedded username/password credentials.
- **Honest prediction & auth boundaries:**
  - `/dashboard-api/predict` and `/dashboard-api/predict/batch` strictly proxy to upstream FastAPI and fail cleanly with HTTP `503` (`api_key_not_configured`) when `SMARTPREDICT_API_KEY` is unset—never fabricating predictions locally.
  - `/dashboard-api/schema`, `/dashboard-api/limits`, and `/dashboard-api/model/info` attempt live FastAPI first (`data_source: 'production_api'`) and fall back explicitly to `deployment/bundle` (`data_source: 'local_bundle_fallback'` with `fallback_reason`) when unconfigured or unreachable, so the UI can display live-vs-fallback provenance accurately.

## 3. Endpoints Used

### Upstream Production FastAPI (`https://customer-churn-prediction-4lza.onrender.com`)
| Endpoint | Method | Auth (`X-API-Key`) | Purpose |
| --- | --- | --- | --- |
| `/health/live` | `GET` | No | Public liveness probe & Render cold-start timing |
| `/api/v1/health` | `GET` | Yes | Readiness, model/preprocessor status & key verification |
| `/api/v1/status` | `GET` | Yes | Upstream service timestamp & status |
| `/api/v1/schema` | `GET` | Yes | Feature schema contract |
| `/api/v1/limits` | `GET` | Yes | Max batch records, request bytes & supported modes |
| `/api/v1/model/info` | `GET` | Yes | Production model metadata & decision threshold |
| `/api/v1/predict` | `POST` | Yes | Single-customer churn prediction |
| `/api/v1/predict/batch` | `POST` | Yes | Batch churn prediction |

### Express BFF Proxy (`/dashboard-api/*`)
- `GET /dashboard-api/diagnostics` — Aggregates public liveness, cold-start detection (`>= 5000 ms`), last successful check timestamp, and protected `/api/v1/health` + `/api/v1/limits` auth verification status (`not_configured`, `verified`, `unauthorized`, `forbidden`, or `unverified_upstream_error`).
- `GET /dashboard-api/health`, `GET /dashboard-api/status` — Strict upstream proxies.
- `GET /dashboard-api/schema`, `GET /dashboard-api/limits`, `GET /dashboard-api/model/info` — Upstream proxies with explicit `data_source` attribution and local bundle fallback.
- `POST /dashboard-api/predict`, `POST /dashboard-api/predict/batch` — Strict upstream proxies (no retries, no local fallback predictions).

## 4. Required Environment Variables

Defined in `.env.example` (no secrets committed):

| Variable | Default / Example | Required For |
| --- | --- | --- |
| `SMARTPREDICT_API_BASE_URL` | `https://customer-churn-prediction-4lza.onrender.com` | Upstream FastAPI target URL |
| `SMARTPREDICT_API_KEY` | *(empty in `.env.example`)* | Protected `/api/v1/*` requests (`X-API-Key`) |
| `SMARTPREDICT_API_KEY_HEADER` | `X-API-Key` | Auth header name |
| `SMARTPREDICT_CONNECT_TIMEOUT_MS` | `10000` | Upstream TCP connect timeout (ms) |
| `SMARTPREDICT_READ_TIMEOUT_MS` | `45000` | Upstream socket read timeout (ms) for Render cold starts |
| `SMARTPREDICT_GET_MAX_RETRIES` | `2` | Bounded retry count for safe `GET` requests |

## 5. Files Changed or Added in C11.1

- **Modified:** `server.ts`, `package.json`, `tsconfig.json`, `.env.example`, `src/server/config.ts`, `src/server/types.ts`, `src/client/api.ts`, `src/client/App.tsx`, `src/client/components/Layout.tsx`, `src/client/components/Metrics.tsx`, `src/client/pages/OverviewPage.tsx`, `src/client/pages/CustomerPredictionPage.tsx`, `src/client/pages/BatchPredictionPage.tsx`, `src/client/pages/ModelInfoPage.tsx`
- **Created:** `src/server/app.ts`, `src/server/upstreamClient.ts`, `src/server/responseValidators.ts`, `src/client/pages/ApiStatusPage.tsx`, `tests/config.test.ts`, `tests/upstreamClient.test.ts`, `tests/clientApi.test.ts`, `tests/batchAndLogic.test.ts`, `tests/serverEndpoints.test.ts`, `reports/c11_1/api_integration_audit.md`, `reports/c11_1/api_reliability_report.md`, `reports/c11_1/testing_report.md`
