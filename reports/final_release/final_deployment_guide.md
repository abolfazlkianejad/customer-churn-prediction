# Final Deployment Guide

**Application:** SmartPredict Node.js 22 + Express 5 + React/Vite Dashboard  
**Production ML API:** `https://customer-churn-prediction-4lza.onrender.com`  
**Date:** 2026-12-14  

## 1. Deployment Verification Matrix

| Deployment Item | Status | Notes |
|---|---|---|
| Production frontend compile (`npm run build`) | **VERIFIED** | Generates `dist/index.html` and hashed assets in `dist/assets/` |
| Express 5 production static serving (`npm start`) | **VERIFIED** | Tested via `attachProductionStatic` integration test; validates `dist/index.html` at startup |
| Server binding (`0.0.0.0`, `PORT`) & Node engine (`>=22.0.0`) | **VERIFIED** | Configured in `server.ts`, `src/server/config.ts`, and `package.json` |
| BFF proxy & CORS / rate limit configuration | **VERIFIED** | Configured in `src/server/app.ts` and `src/server/upstreamClient.ts` |
| Legacy root `Dockerfile` / `docker-compose.yml` | **NOT APPLICABLE** | Targets the separate Python FastAPI service (`requirements-runtime.txt`, `smartpredict.cli.serve`); left unmodified |
| Live production deployment with `SMARTPREDICT_API_KEY` | **BLOCKED** | Requires runtime `SMARTPREDICT_API_KEY` injection; do not deploy without configuring secret |

## 2. Node.js Web Service Deployment Steps

- **Build Command:**
  ```bash
  npm install && npm run build
  ```
- **Start Command:**
  ```bash
  npm start
  ```
  (`NODE_ENV=production tsx server.ts`)
- **Platform Health Check Path:** `/health/live` (returns HTTP `200` `{"status":"ok"}` with `Cache-Control: no-store`).

## 3. Required Production Environment Variables

Configure via the hosting platform's secret manager (never commit `.env` or embed secrets in Vite client env vars):

| Variable | Required Value |
|---|---|
| `PORT` | Platform-assigned port (`3000` default) |
| `SMARTPREDICT_ENVIRONMENT` | `production` |
| `SMARTPREDICT_ALLOW_UNAUTHENTICATED` | `false` |
| `SMARTPREDICT_API_BASE_URL` | `https://customer-churn-prediction-4lza.onrender.com` |
| `SMARTPREDICT_API_KEY` | *(Production API key matching the Render FastAPI service)* |
| `SMARTPREDICT_API_KEY_HEADER` | `X-API-Key` |
| `SMARTPREDICT_ALLOWED_ORIGINS` | *(Comma-separated origins if accessed across domains, e.g. `https://dashboard.example.com`)* |

## 4. Post-Configuration Verification Procedure

Once `SMARTPREDICT_API_KEY` is configured in the server environment:

1. Open the **API Status** page and click **Check API Status** (or request `GET /dashboard-api/diagnostics`):
   - Confirm `API availability = Available`, `Authentication status = Verified (HTTP 200)`, and `Artifacts ready = True`.
2. Open **Customer Prediction**, click **Load sample customer** (`DEMO-001`), and submit **Get prediction**:
   - Confirm `POST /dashboard-api/predict` returns HTTP `200`, `labels[0]` (`0` or `1`), probability `[0, 1]`, `threshold = 0.46`, and `feature_names` length `45`.
3. Open **Batch Prediction**, upload a small valid UTF-8 `.csv` sample (`customerID` + 19 input columns), click **Score CSV**, and confirm chunk scoring + **Download predictions CSV** (`smartpredict_predictions.csv`).
