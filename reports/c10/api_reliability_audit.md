# C10 API Reliability and Security Audit

## Actual routes

Defined in `src/smartpredict/api/routes/endpoints.py` and `app.py`, mounted under `/api/v1`:

- `GET /health/live` (public, no auth, no artifacts)
- `GET /api/v1/health`
- `GET /api/v1/schema`
- `GET /api/v1/limits`
- `GET /api/v1/status`
- `GET /api/v1/model/info`
- `POST /api/v1/predict`
- `POST /api/v1/predict/batch`

## Local test results (TestClient, real production bundle, synthetic local key)

| Check | Result |
|---|---|
| Application startup with real bundle | Pass |
| `/health/live` without key | 200 `{"status":"ok"}` |
| `/api/v1/health` without key | 401 `unauthorized` |
| `/api/v1/health` with wrong key | 401 `unauthorized` |
| `/api/v1/health` with key | 200 `ok`, artifacts ready, model/preprocessor loaded, `xgboost` |
| `/api/v1/schema` | 200; 21 fields, 20 required, 11 response keys |
| `/api/v1/limits` | 200; batch/body limits reported |
| `/api/v1/status` | 200; `service`, `checked_at` |
| `/api/v1/model/info` | 200; xgboost, 45 features, threshold 0.46; metadata sanitized (no raw filesystem path) |
| `/api/v1/predict` valid | 200 |
| `/api/v1/predict` invalid (missing/category/numeric) | 400 with structured `detail` |
| `/api/v1/predict` without key | 401 |
| `/api/v1/predict/batch` valid (3 distinct records) | 200; labels `[1,0,1]`, IDs preserved |
| `/api/v1/predict/batch` duplicate IDs | 400 `DUPLICATE_ID` |
| `/api/v1/predict/batch` empty | 422 `validation_error` |
| `/api/v1/predict/batch` over limit | 400 explicit message |
| Oversized body | 413 `request_too_large` |
| Error envelope | Uniform `{"detail": {"code", "message", ...}}` |

The project's own API suites also pass: `tests/test_api` (including auth, public liveness, discovery, request guards, status auth) as part of the full run.

## External deployed API (Render) - read-only checks only

Performed without credentials and without state changes:

| Check | Result |
|---|---|
| `GET https://customer-churn-prediction-4lza.onrender.com/health/live` | **200** `{"status":"ok"}` |
| `GET https://customer-churn-prediction-4lza.onrender.com/api/v1/health` without key | **401** structured `unauthorized` |

Notes:

- The first liveness attempt timed out after 30 s (likely Render free-tier cold start); a retry with a 90 s timeout returned 200. Cold-start behavior is therefore observed but not benchmarked.
- **Authenticated external endpoints are NOT VERIFIED**: no API key was available, and secrets were neither requested nor handled. External prediction, schema, model info, and batch behavior were not tested.
- No destructive or state-changing request was made.

## Security review

- API key comparison uses `hmac.compare_digest` in the ASGI middleware.
- Production settings require a non-empty ASCII API key and reject `allow_unauthenticated=true`.
- `/health/live` is the only public path; everything else requires the header.
- Error responses are sanitized; metadata projection removes internal filesystem paths.
- API key is excluded from repr and never returned by endpoints.
- No secret value was printed in this audit.

## Limits

- Enforced: `max_request_bytes` (default 1,000,000, counted on actual received bytes) and `max_batch_records` (default 1000).
- **No request-rate limiter** is implemented. "Limits" in the API refers to body/batch size only.
- The batch endpoint validates duplicate `customerID` values and rejects them.

## Unverified items

- Authenticated behavior of the deployed Render service.
- Deployed environment variables, Python version, and build configuration (no repository `render.yaml`; no access to Render settings).
- Actual rate-limiting behavior at the Render platform/proxy level (not implemented in the app).
- Docker image runtime (not built in C10; not required by C10).
