# C10 Deployment Readiness Report

## Repository deployment assets

| Asset | Status |
|---|---|
| `Dockerfile` | Present: pinned Python 3.13 image digest, CPU runtime requirements only, non-root user (UID 10001), healthcheck, `CMD python -m smartpredict.cli.serve` |
| `docker-compose.yml` | Present: production environment, required `SMARTPREDICT_API_KEY` from env, read-only artifact mounts, healthcheck |
| `requirements-runtime.txt` | Present: inference-only pins |
| `deployment/bundle/` | Present: byte-identical production model/report bundle |
| `render.yaml` / `Procfile` | **Absent** - Render deployment is documented as manual |
| Streamlit deployment config | **Absent** |

## Configuration inspected (names only; no secret values)

- `SMARTPREDICT_ENVIRONMENT=production` requires a non-empty ASCII `SMARTPREDICT_API_KEY` and rejects unauthenticated access.
- `SMARTPREDICT_API_KEY_HEADER` (default `X-API-Key`).
- `SMARTPREDICT_MODELS_DIR`, `SMARTPREDICT_REPORTS_DIR`, `SMARTPREDICT_CONFIGS_DIR` for artifact locations.
- `SMARTPREDICT_API_HOST=0.0.0.0`, `SMARTPREDICT_API_PORT`, `SMARTPREDICT_API_PREFIX=/api/v1`, `PORT` (platform-provided).
- `SMARTPREDICT_LOG_FORMAT=json`, `SMARTPREDICT_LOG_LEVEL`, `SMARTPREDICT_LOG_TO_FILE=false`, `SMARTPREDICT_MAX_REQUEST_BYTES`, `SMARTPREDICT_MAX_BATCH_RECORDS`.
- `.env.example` contains placeholders only; `.env` and `.streamlit/secrets.toml` exist locally and are git-ignored. Their values were not read for this report.

## Docker specifics

- Runtime image copies `configs`, `deployment/bundle/models`, and `deployment/bundle/reports`; it does not copy `artifacts/` or raw data.
- Env defaults point the loader at `/app/deployment/bundle/models` and `/app/deployment/bundle/reports`.
- `/app/artifacts/models` and `/app/artifacts/reports` are created for compatibility, but Compose overrides them with read-only host mounts of `artifacts/models` and `artifacts/reports`.
- Working directory is `/app`; the package is installed as a wheel.
- **Docker build/runtime is NOT VERIFIED in C10** (not built; the C10 brief does not require it).

## Render deployment

- The live service `https://customer-churn-prediction-4lza.onrender.com` responded in C10: `/health/live` 200 after cold start; unauthenticated `/api/v1/health` 401.
- The repository contains no Render manifest, so the live start command, Python version, build command, environment variables, instance type, and logs are **NOT VERIFIED** from the repository.
- No Render setting was read, changed, or redeployed by C10.
- The API documentation states Render Free resource/startup/sleep limits are not verified. C10 observed a >30 s cold start.

## Local vs deployment differences

| Aspect | Local | Deployed |
|---|---|---|
| OS | Windows 11 | Linux container/platform (not inspected) |
| Artifact source | `artifacts/models` + `artifacts/reports` | Render service configuration (not verified); Docker would use `deployment/bundle` |
| Auth key | Synthetic local audit key only | Injected by platform (not accessed) |
| Cold start | ~3.5 s fresh process | >30 s observed on free tier |
| Rate limiting | None in app | None in app; platform behavior unknown |

## Health, logging, error handling

- Health: `/health/live` public liveness; `/api/v1/health` authenticated readiness; Docker HEALTHCHECK uses `smartpredict.deployment.healthcheck`.
- Logging: structured JSON option; no secret values in logs by design.
- Errors: uniform sanitized envelope; artifact failures map to 503, validation to 400/422, oversized bodies to 413.

## Unverified items

- Render build/start configuration, environment variables, Python version, resource limits, and logs.
- Authenticated behavior of the deployed API.
- Docker image build and runtime.
- Streamlit deployment.
