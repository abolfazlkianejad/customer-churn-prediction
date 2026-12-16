# C11.1 — Testing & Verification Report

## 1. Automated Test Suite

Test runner: Node.js native test runner via `tsx` (`npm test` -> `node --import tsx --test tests/*.test.ts`).

### Latest Observed Run (`npm test`)
- **Total tests:** `18`
- **Passed:** `18`
- **Failed:** `0`
- **Skipped:** `0`
- **Duration:** `4327.97 ms`

### Coverage Breakdown by Test File

| Test File | Tests | Scope Covered |
| --- | --- | --- |
| `tests/batchAndLogic.test.ts` | 4 | Input record validation (`validateRecord`), CSV schema & duplicate ID checks (`csvValidation`), chunk sizing & partial-failure isolation (`makeChunks`, `processBatch`), CSV formula-injection neutralization (`predictionsToCsv`) |
| `tests/clientApi.test.ts` | 3 | Client `GET` retry on `503`, fail-fast on `401`/`403`/`500`, `AbortController` timeout, `invalid_json`, `429` `Retry-After` extraction, `POST` non-retry policy, concurrent duplicate `POST` lock (`409 duplicate_submission`) |
| `tests/config.test.ts` | 4 | `validateUpstreamBaseUrl` valid/invalid schemes & embedded-credential rejection, seconds/ms timeout parsing, missing vs. trimmed `SMARTPREDICT_API_KEY` handling |
| `tests/serverEndpoints.test.ts` | 3 | Live BFF `createApp()` HTTP integration: `/dashboard-api/diagnostics` (`not_configured`, `verified`, `unauthorized` `401`, `forbidden` `403`, `cold_start_suspected`), `/dashboard-api/model/info` live vs. fallback attribution, `/dashboard-api/predict` `503 api_key_not_configured` guard and proxied prediction |
| `tests/upstreamClient.test.ts` | 4 | `X-API-Key` header attachment & missing-key rejection, `GET`-only retry/backoff on `503`/`429`, non-retry on `401`/`403`/`500`/`POST`, `invalid_json` & `invalid_response_format` rejection, real socket `read_timeout` enforcement against a slow local HTTP server |

## 2. Live Production Probe Results (Render FastAPI)

Target: `https://customer-churn-prediction-4lza.onrender.com`

| Probe | Outcome | Observed Latency | Notes |
| --- | --- | --- | --- |
| `GET /health/live` (`--max-time 15`) | Timed out (`000`) | `15.001s` | Triggered Render cold start |
| `GET /health/live` (`--max-time 60`) | **HTTP `200`** (`{"status":"ok"}`) | `34.135s` | Cold-start completion verified |
| `GET /health/live` (warm) | **HTTP `200`** (`{"status":"ok"}`) | `0.202s` | Warm public liveness verified |
| `GET /api/v1/health` (no `X-API-Key`) | **HTTP `401`** (`unauthorized`) | `0.138s` | Auth enforcement verified |
| Authenticated `/api/v1/*` with real key | **Unverified** | N/A | `SMARTPREDICT_API_KEY` not set in environment |

## 3. Build & Typecheck Verification

- `npm run build` (`compile_applet`): **Passed** (both client Vite bundle and server compilation clean).
- `npm run lint` (`tsc --noEmit` via `lint_applet`): **Passed** (0 TypeScript errors across `src/` and `tests/`).
