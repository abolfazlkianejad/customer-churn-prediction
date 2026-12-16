# C12 Deployment Readiness Report

**Target Application:** SmartPredict Node.js 22 + Express 5 BFF + React/Vite Dashboard  
**Separately Hosted ML Service:** `https://customer-churn-prediction-4lza.onrender.com`  
**Date:** 2026-12-14  

## Summary Classification

| Deployment Criterion | Status | Evidence / Notes |
|---|---|---|
| Production frontend build (`npm run build`) | **PASS** | Compiles Vite SPA into `dist/` cleanly |
| Express 5 production static hosting (`npm start` / `server.ts`) | **PASS** | Replaced broken `app.get('*')` with `attachProductionStatic()` (`app.use(...)`), validates `dist/index.html`, serves SPA + JSON `404` API errors |
| Production security posture enforced by config | **PASS** | `SMARTPREDICT_ENVIRONMENT=production` forces strict authentication and HTTPS-only non-private upstreams; `.env.example` defaults `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false` |
| Health check & port binding (`0.0.0.0`, `PORT`) | **PASS** | `server.ts` listens on `0.0.0.0` using `PORT` (`3000` default) and exposes `GET /health/live` |
| Python FastAPI container files (`Dockerfile`, `docker-compose.yml`) | **NOT APPLICABLE (Legacy Python Service)** | Root `Dockerfile` and `docker-compose.yml` target the separate Python ML service (`src/smartpredict/`), not this Node.js BFF |
| End-to-end production deployment with live Render auth | **BLOCKED** | Requires `SMARTPREDICT_API_KEY` secret injected in the deployment environment |

## Production Startup Procedure (Node.js BFF + React)

1. Install dependencies:
   ```bash
   npm install
   ```
2. Build static frontend assets:
   ```bash
   npm run build
   ```
3. Configure required production environment variables in the host secret manager:
   - `SMARTPREDICT_ENVIRONMENT=production`
   - `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`
   - `SMARTPREDICT_API_BASE_URL=https://customer-churn-prediction-4lza.onrender.com`
   - `SMARTPREDICT_API_KEY=<production-secret>`
   - Optional: `SMARTPREDICT_ALLOWED_ORIGINS=https://your-dashboard-domain.example`
4. Start the Express server:
   ```bash
   npm start
   ```

## Troubleshooting Notes

- **Missing build error on startup:** `attachProductionStatic` throws immediately if `dist/index.html` is missing—run `npm run build` before `npm start`.
- **Cold-start delays (`5s–30s+`):** Render Free tier suspends idle services. Keep `SMARTPREDICT_READ_TIMEOUT_MS=45000` (default) so the initial request survives cold starts; the **API Status** page surfaces cold-start conditions automatically.
- **Unauthenticated fallback behavior:** If `SMARTPREDICT_API_KEY` is omitted, metadata pages (`Overview`, `Model Information`) display `Local Bundle Fallback` while predictions return HTTP `503` (`api_key_not_configured`).
