# Final Architecture Review

**Date:** 2026-12-14  
**Scope:** SmartPredict Node.js 22 + Express 5 + React + TypeScript + Vite Web Application  

## Classification Summary

| Architectural Area | Status | Evidence |
|---|---|---|
| Frontend (`src/client/`) -> Express BFF (`src/server/`) -> Production FastAPI separation | **VERIFIED** | React calls `/dashboard-api/*` exclusively; Express injects `X-API-Key` server-side via `UpstreamApiClient` |
| Preservation of Python ML model (`xgboost`, `45` features, threshold `0.46`) | **VERIFIED** | `deployment/bundle/models/model_metadata.json`, `configs/data.yaml`, and reports remain unmodified; no retraining or C6–C9 promotion |
| Elimination of synthetic local ML inference fallback | **VERIFIED** | Removed heuristic `scoreNormalizedRecord`/`predictFromRaw` from `src/server/inference.ts`; `/api/v1/predict` and `/predict/batch` validate input schema and forward exclusively to `UpstreamApiClient` |
| Express 5 production static serving (`attachProductionStatic` in `server.ts`) | **VERIFIED** | Verified by `tests/serverEndpoints.test.ts` (serves `index.html` SPA without Express 5 wildcard crash and returns JSON `404` for unknown `/api/v1/*` and `/dashboard-api/*` routes) |
| Transparent read-only metadata fallback without fake predictions | **VERIFIED** | Only `GET /schema`, `/limits`, and `/model/info` fall back to `deployment/bundle` with `data_source: "local_bundle_fallback"`; prediction routes fail closed |
| Separation from legacy root `Dockerfile` & `docker-compose.yml` | **VERIFIED** | Root container files belong to the separately hosted Python FastAPI backend (`requirements-runtime.txt`, `smartpredict.cli.serve`) and were left untouched |

## Architectural Integrity Notes

- **Server Modules (`src/server/`):** `config.ts`, `artifacts.ts`, `inference.ts`, `rateLimit.ts`, `responseValidators.ts`, `types.ts`, `upstreamClient.ts`, `app.ts`.
- **Client Modules (`src/client/`):** `App.tsx`, `api.ts`, `batch.ts`, `logic.ts`, `components/Layout.tsx`, `components/Metrics.tsx`, `pages/OverviewPage.tsx`, `pages/ApiStatusPage.tsx`, `pages/CustomerPredictionPage.tsx`, `pages/BatchPredictionPage.tsx`, `pages/ModelInfoPage.tsx`.
- **Zero Circular or Misplaced Responsibilities:** Browser code never accesses `process.env`, `deployment/bundle`, or `SMARTPREDICT_API_KEY`.
