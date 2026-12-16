# C11.1 — API Reliability & Cold-Start Report

## 1. Empirical Render Production Observations

During inspection of `https://customer-churn-prediction-4lza.onrender.com`:

- **Cold start latency:** Initial `GET /health/live` with a `15s` timeout aborted before completion (`000`, `15.001s`). Extending the timeout to `60s` succeeded with HTTP `200` (`{"status":"ok"}`) in **`34.135s`**.
- **Warm latency:** Immediate follow-up requests completed in **`0.202s`** (`GET /health/live`, HTTP `200`) and **`0.138s`** (`GET /api/v1/health` without key, HTTP `401` `{"detail":{"code":"unauthorized","message":"Missing or invalid API key."}}`).
- **Design implication:** Using a single short `10s` request timeout causes false failures on Render cold starts, while blindly lengthening TCP connect timeouts masks unreachable hosts.

## 2. Server-Side Reliability (`src/server/upstreamClient.ts`)

`UpstreamApiClient` uses Node's `node:http` and `node:https` modules directly to separate connection establishment from socket idle/read waiting:

- **Separate connect & read timeouts:**
  - `connectTimeoutMs` (`10,000 ms` default): Enforced until the TCP socket connects (or TLS handshake completes), failing fast with `connect_timeout` on dead networks.
  - `readTimeoutMs` (`45,000 ms` default): Enforced via socket activity timeout (`req.setTimeout`), allowing Render Free cold starts (~30–40s) to finish without premature aborts, failing cleanly with `read_timeout` if the server stalls.
- **No open redirects:** Redirects are not followed automatically so `X-API-Key` headers cannot leak to third-party origins.
- **Safe `GET`-only retry policy:**
  - Safe `GET` endpoints (`live`, `health`, `status`, `schema`, `limits`, `modelInfo`) retry up to `SMARTPREDICT_GET_MAX_RETRIES` (`2` default, capped at `4`) on `connection_error`, `connect_timeout`, `read_timeout`, and HTTP `429`, `502`, `503`, `504`.
  - Exponential backoff (`500 ms * 2^attempt` with jitter) respects upstream `Retry-After` headers when present.
  - Non-transient client/server errors (`400`, `401`, `403`, `404`, `422`, `500`), `invalid_json`, `invalid_response_format`, and `api_key_not_configured` are **never retried**.
  - **Prediction `POST` requests (`/predict`, `/predict/batch`) are NEVER retried** (`maxAttempts = 1`) to avoid duplicate scoring or server load.
- **Runtime payload validation (`src/server/responseValidators.ts`):** Every upstream response is parsed safely and validated against expected fields and types before reaching the BFF caller or React UI (`invalid_json` / `invalid_response_format`).

## 3. Client-Side Reliability & UX (`src/client/api.ts` & Pages)

- **Request timeouts & cancellation:** `createApiClient` enforces `AbortController` timeouts (`55,000 ms` default to exceed the server's `45,000 ms` read timeout) and propagates React `useEffect` unmount `AbortSignal`s cleanly.
- **Concurrent duplicate `POST` guard:** `inFlightPosts` tracks active `POST:/dashboard-api/...` keys and rejects simultaneous duplicate clicks with `409 duplicate_submission`, paired with disabled submit buttons and loading labels in `CustomerPredictionPage` and `BatchPredictionPage`.
- **Cold-start feedback (`ColdStartNotice`):** Diagnostics, Overview, Customer Prediction, Batch Prediction, and Model Information pages trigger a non-blocking cold-start notice when requests remain pending past `3.5 seconds` (or when `diagnostics.cold_start_suspected` is true).
- **Clear error mapping (`ApiErrorBanner`):** Distinguishes `api_key_not_configured`, `401`, `403`, `429` (including `retry_after_seconds`), `500`, `timeout`/`read_timeout`, `invalid_json`, and `invalid_response_format` with actionable guidance.

## 4. Known Limitations & Unverified Authenticated Paths

- `SMARTPREDICT_API_KEY` is not provisioned in this workspace environment. As a result, live authenticated requests to `/api/v1/health`, `/api/v1/status`, `/api/v1/schema`, `/api/v1/limits`, `/api/v1/model/info`, `/api/v1/predict`, and `/api/v1/predict/batch` against Render remain **unverified against the live server** (their contract and header forwarding are verified in automated tests using controlled transport mocks).
- When `SMARTPREDICT_API_KEY` is unset, schema, limits, and model metadata pages display bundled `deployment/bundle/` fallback data with explicit `Local Bundle Fallback` badges, while single and batch predictions remain disabled with an explicit `api_key_not_configured` message.
