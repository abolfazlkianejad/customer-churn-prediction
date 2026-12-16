# C12 Testing & QA Report

**Scope:** Automated unit/integration tests, TypeScript check, Vite production build, bundle secret scan, dependency audit, and live public Render checks  
**Date:** 2026-12-14  

## Summary Classification

| Verification Suite / Check | Status | Result & Evidence |
|---|---|---|
| Node test suite (`npm test`) | **PASS** | `24 passed`, `0 failed` across 5 test files (`node --import tsx --test tests/*.test.ts`) |
| TypeScript validation (`npm run lint`) | **PASS** | `tsc --noEmit` exited `0` with zero errors |
| Production frontend build (`npm run build`) | **PASS** | `vite build` succeeded cleanly and generated `dist/` |
| Dependency security audit (`bun audit`) | **PASS** | `0` vulnerabilities found across `210` packages |
| Compiled bundle secret scan (`grep` on `dist/`) | **PASS** | Zero API key values, tokens, or secrets in compiled JS (`dist/assets/*.js`) |
| Public Render liveness (`GET /health/live`) | **PASS** | Returned HTTP `200` |
| Unauthenticated Render auth guard (`GET /api/v1/health`) | **PASS** | Returned HTTP `401` when `X-API-Key` is omitted |
| Live authenticated Render tests (`/api/v1/*`) | **BLOCKED** | `SMARTPREDICT_API_KEY` not configured in environment |
| Python / Streamlit test suites | **NOT APPLICABLE** | Workspace contains Node.js 22 + Express + React codebase only |

## Automated Test Breakdown (`24 / 24` Passing)

1. **`tests/batchAndLogic.test.ts` (Tests 1–5)**
   - Schema validation catches missing fields, out-of-range numbers, and invalid categories.
   - CSV header/column validation detects missing columns and duplicate `customerID` values.
   - `makeChunks` respects `maxBatchRecords` and `maxRequestBytes`; `processBatch` handles partial chunk failures without fabricating rows and reports progress.
   - `predictionsToCsv` neutralizes spreadsheet formula-injection prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`).
   - `validateCsvFileMeta` and `sanitizeUploadedFilename` reject invalid extensions/MIME types/oversized files and strip path traversal.
2. **`tests/clientApi.test.ts` (Tests 6–9)**
   - Browser `apiClient` retries `GET` on `503` and stops on `401`/`403`/`500`.
   - Handles timeout, invalid JSON, and `429 Retry-After`.
   - Never retries `POST` and blocks concurrent duplicate submissions (`duplicate_submission`).
   - Rejects prediction responses with out-of-range probabilities or mismatched array lengths.
3. **`tests/config.test.ts` (Tests 10–15)**
   - Validates HTTPS URLs and strips trailing slashes; rejects embedded credentials and unsupported schemes.
   - Parses seconds-based timeouts and preserves missing API keys as `null`.
   - Trims `SMARTPREDICT_API_KEY` without leaking secrets in error strings.
   - Blocks SSRF targets (loopback, private subnets, CGNAT, cloud metadata, `.local`/`.internal`) and non-HTTPS URLs by default.
   - Enforces `allowUnauthenticated = false` and `allowLocalUpstream = false` when `SMARTPREDICT_ENVIRONMENT=production`.
4. **`tests/serverEndpoints.test.ts` (Tests 16–20)**
   - Reports live availability and `not_configured` when key is missing while failing closed (`503`) on `/dashboard-api/predict`.
   - Proxies live authenticated production payloads (`45` features, `0.46` threshold) when valid key is supplied to transport.
   - Distinguishes `401` unauthorized, `403` forbidden, and cold-start latency (`>= 5,000 ms`).
   - Verifies HTTP security headers (`nosniff`, `no-referrer`, `no-store`, no `X-Powered-By`), CORS `403` preflight rejection without wildcards, sliding-window `429` rate limiting with `Retry-After`, and fail-closed `/api/v1/health` (`503`) in production.
   - Verifies `attachProductionStatic` SPA fallback and JSON `404` for unknown API paths without Express 5 wildcard crashes.
5. **`tests/upstreamClient.test.ts` (Tests 21–24)**
   - Attaches `X-API-Key` header on authenticated endpoints and rejects when missing.
   - Retries safe `GET` on `503`/`429`, never retries `401`/`403`/`500` or `POST`.
   - Rejects invalid JSON, invalid schemas, and out-of-range probabilities; scrubs Bearer tokens and keys from error messages.
   - Enforces real socket `read_timeout` against a slow HTTP server.
