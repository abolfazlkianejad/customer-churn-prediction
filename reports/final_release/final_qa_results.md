# Final QA Results

**Date:** 2026-12-14  
**Environment:** Node.js 22 · Vite `v8.4.2` · TypeScript (`tsc --noEmit`) · Bun `v1.4.5`  

## Command Execution Summary

| Check | Command | Outcome | Count / Details |
|---|---|---|---|
| Automated Test Suite | `npm test` (`node --import tsx --test tests/*.test.ts`) | **VERIFIED (PASS)** | `25 passed`, `0 failed`, `0 skipped` (`~3.9s`) |
| TypeScript Type Check | `npm run lint` (`tsc --noEmit`) | **VERIFIED (PASS)** | Exited `0` with zero type errors |
| Production Build | `npm run build` (`vite build`) | **VERIFIED (PASS)** | Built `dist/index.html` (`0.88 kB`), CSS (`22.84 kB`), JS (`523.32 kB`) in `571ms` |
| Dependency Security Audit | `bun audit` | **VERIFIED (PASS)** | `No vulnerabilities found (checked 210 packages)` |
| Bundle Secret Scan | `grep -rnE ... dist/` | **VERIFIED (PASS)** | Zero private keys, API keys, or secrets in compiled assets |
| Live Public Liveness | `curl https://customer-churn-prediction-4lza.onrender.com/health/live` | **VERIFIED (PASS)** | HTTP `200` |
| Live Unauth Auth Guard | `curl https://customer-churn-prediction-4lza.onrender.com/api/v1/health` | **VERIFIED (PASS)** | HTTP `401` |
| Live Authenticated API Flow | N/A | **BLOCKED** | `SMARTPREDICT_API_KEY` not present in environment |

## Coverage by Test File (`25 / 25` Tests)

- **`tests/batchAndLogic.test.ts` (6 tests):** Record schema validation, CSV column/duplicate-ID checks, chunk limits (`maxBatchRecords`, `maxRequestBytes`) + partial failure progress, CSV formula-injection neutralization, file upload metadata/filename sanitization, and fatal auth (`401`/`403`/`api_key_not_configured`) chunk short-circuiting.
- **`tests/clientApi.test.ts` (4 tests):** GET `503` retries + `401`/`403`/`500` stop, timeout/`invalid_json`/`429 Retry-After` handling, POST zero-retry + duplicate submission blocking, and client prediction payload bounds validation.
- **`tests/config.test.ts` (6 tests):** Valid HTTPS normalization, embedded credential & scheme rejection, seconds-based timeouts, non-leaky `SMARTPREDICT_API_KEY` trimming, SSRF blocking (including dotted & hex `::ffff:` IPv4-mapped IPv6 targets), and forced production auth/HTTPS settings.
- **`tests/serverEndpoints.test.ts` (5 tests):** Missing key `not_configured` + `503` prediction fail-closed, mocked authenticated proxy (`45` features, `0.46` threshold), `401`/`403`/cold-start latency classification, security headers + cross-origin `OPTIONS`/`POST` `403` blocking + invalid batch item `422` + `429 Retry-After` rate limiting + strict `/api/v1` production auth, and `attachProductionStatic` SPA + JSON `404` hosting.
- **`tests/upstreamClient.test.ts` (4 tests):** `X-API-Key` header injection & missing-key error, GET-only retries vs. zero POST retries, invalid JSON/shape/out-of-range probability rejection + verbatim key/Bearer scrubbing, and real socket `read_timeout` enforcement.
