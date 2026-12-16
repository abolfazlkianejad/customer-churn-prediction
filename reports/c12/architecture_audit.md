# C12 Architecture Audit Report

**Scope:** SmartPredict Node.js 22 + Express 5 + React + TypeScript + Vite web application  
**Date:** 2026-12-14  

## Summary Classification

| Requirement | Status | Evidence |
|---|---|---|
| React Dashboard -> Express BFF -> FastAPI -> ML Core separation | **PASS** | `src/client/api.ts` calls `/dashboard-api/*` only; `src/server/app.ts` proxies to `UpstreamApiClient` (`src/server/upstreamClient.ts`) |
| No model retraining or experimental C6–C9 promotion | **PASS** | `deployment/bundle/models/model_metadata.json` remains untouched (`xgboost`, `45` features, threshold `0.46`, `optimized_candidate_deployed: false`) |
| Production Express static serving stability (Express 5) | **PASS** | Fixed critical Express 5 `app.get('*')` crash in `server.ts` by implementing `attachProductionStatic()` with `app.use(...)` fallback and verified in `tests/serverEndpoints.test.ts` |
| Safe metadata fallback without fabricated predictions | **PASS** | `src/server/app.ts` falls back to `deployment/bundle` only on `GET /schema`, `/limits`, `/model/info` with `data_source: "local_bundle_fallback"`; `/predict` and `/predict/batch` fail closed |
| Legacy Python/Streamlit artifacts in root | **PASS (Documented)** | Root `Dockerfile` and `docker-compose.yml` describe the separate Python FastAPI service and are documented accurately in `README.md` and `deployment_readiness.md` |

## Detailed Findings

### 1. Critical Fix: Express 5 Production Wildcard Bug (`server.ts`)
- **Issue:** `server.ts` originally used `app.get('*', ...)` inside the `NODE_ENV=production` branch, which fails at runtime under `express@^5.3.0` (`path-to-regexp` v8 does not accept bare `'*'`). Additionally, missing `dist/index.html` errors were deferred until request time and unknown API routes could fall through to HTML.
- **Resolution:** Extracted `export function attachProductionStatic(app, distDir, apiPrefix)` in `server.ts`. It validates `dist/index.html` at startup, mounts `express.static(distDir)`, returns structured JSON `404` (`detail.code: "not_found"`) for unknown `/dashboard-api/*` or `/api/v1/*` paths, and serves `index.html` only for `GET`/`HEAD` requests. Lazy-loaded `vite` only when `NODE_ENV !== 'production'`.
- **Verification:** Covered by automated test `Production static hosting serves SPA without Express 5 wildcard crash and returns 404 JSON for unknown API routes` in `tests/serverEndpoints.test.ts`.

### 2. Modular Component Boundaries
- **Server (`src/server/`):** Clean separation across `config.ts` (env parsing & SSRF validation), `artifacts.ts` (bundle loading & filesystem path redaction), `inference.ts` (local `/api/v1/*` contract schema validator & fallback scorer when explicitly configured for local testing), `rateLimit.ts` (bounded IP sliding-window throttling), `responseValidators.ts` (strict upstream JSON contract guards), `upstreamClient.ts` (Node `http`/`https` transport with timeouts & retries), and `app.ts` (routing, CORS, security headers, error envelope).
- **Client (`src/client/`):** Typed API client (`api.ts`), pure CSV validation/chunking/sanitization helpers (`batch.ts`, `logic.ts`), shared layout and metric banners (`components/Layout.tsx`, `components/Metrics.tsx`), and five page modules (`OverviewPage`, `ApiStatusPage`, `CustomerPredictionPage`, `BatchPredictionPage`, `ModelInfoPage`).
- **Consistency:** Both server and client validate prediction payloads consistently (`n_records >= 1`, binary labels `0`/`1`, probabilities in `[0, 1]`, threshold strictly in `(0, 1)`, matching array lengths).
