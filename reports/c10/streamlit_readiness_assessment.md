# C10 Streamlit Readiness Assessment

C10 does not build, modify, or deploy the dashboard. This assesses whether the existing API and project can support the public interactive dashboard phase.

## What already exists

- A complete Streamlit implementation in `dashboard/`: `app.py` with multipage navigation, `1_Overview`, `2_Customer_Prediction`, `3_Batch_Prediction`, `4_Model_Information`, shared components (forms, charts, metrics), CSV processing, formatting and logic helpers.
- A typed HTTPX client (`dashboard/api_client.py`) that never imports model code or loads artifacts. All inference goes through FastAPI.
- Server-side configuration (`dashboard/config.py`): API key read from Streamlit secrets or environment, never from page inputs or URLs; `repr=False` on the key; TLS verification enabled.
- Dashboard tests: 39 passed.
- Documentation: `docs/dashboard.md`.
- Separate dependency file: `dashboard/requirements.txt` (`streamlit==1.68.0`, `httpx==0.28.1`, `pandas==2.3.0`).

## API capabilities available to the dashboard

| Need | Endpoint | Status |
|---|---|---|
| Input schema, required fields, allowed values, ranges | `GET /api/v1/schema` | Available (local verified) |
| Operational limits | `GET /api/v1/limits` | Available |
| Readiness | `GET /api/v1/health` | Available |
| Liveness | `GET /api/v1/status`, `/health/live` | Available |
| Model metadata (sanitized) | `GET /api/v1/model/info` | Available |
| Single prediction (probability + label + threshold) | `POST /api/v1/predict` | Available |
| Batch prediction | `POST /api/v1/predict/batch` | Available |
| Structured errors | Uniform `detail` envelope | Available |
| Authentication | `X-API-Key` header | Available |

The API returns churn probability, binary label, and threshold; it does **not** return a risk category, and the dashboard must not invent one.

## Gaps and risks for C11

1. **Authenticated external verification is missing.** The deployed Render service answered `/health/live` (200) and rejected an unauthenticated `/api/v1/health` (401) in C10, but no key was available to verify authenticated external calls. This must be verified in C11 with server-side secrets.
2. **Secrets management.** `.streamlit/secrets.toml` exists locally and is git-ignored. It must never be committed or printed. C11 needs an explicit server-side secret strategy for the dashboard host.
3. **Deployment target.** No Streamlit deployment configuration exists. Streamlit Community Cloud (or another host) is not configured or verified. The dashboard cannot reach `127.0.0.1` from a cloud host; `SMARTPREDICT_API_BASE_URL` must point to the Render API.
4. **Dependency pin mismatch.** `dashboard/requirements.txt` pins `httpx==0.28.1`, while the local `.venv` has `httpx 0.29.0`. Tests pass locally, but C11 should install the pinned file or reconcile the pin deliberately (no change was made in C10).
5. **Cold start / UX.** Render free-tier cold start exceeded 30 s on the first C10 request. The dashboard should show a clear timeout/retry message and use the documented read timeout.
6. **Model information display.** `/model/info` exposes `final_test` metadata from the production bundle. That is a previously inspected historical test result; if the dashboard shows it, it must be labeled as such, not as expected accuracy.
7. **No rate limiting** in the API; batch limits are 1000 records / 1 MB by default. The dashboard should chunk atomically (already implemented) and surface failures honestly.
- **Streamlit version**: 1.68.0 installed in `.venv` and pinned in the dashboard requirements.

## Prerequisites for C11

- [ ] Confirm the public dashboard host and the Render API base URL.
- [ ] Inject `SMARTPREDICT_API_KEY` server-side on both the API and dashboard hosts (same key), never in the repo.
- [ ] Verify authenticated external `/health`, `/schema`, `/model/info`, `/predict`, `/predict/batch`.
- [ ] Reconcile or install the pinned dashboard dependencies.
- [ ] Configure and verify dashboard deployment (not done in C10).
- [ ] Add a live-API smoke test and timeout/retry UX.
- [ ] Ensure any displayed model metrics are labeled with their protocol and inspected-test status.
- [ ] Do not add a risk category or rethreshold in the dashboard; use the backend `threshold`.
