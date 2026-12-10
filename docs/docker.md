# Docker / CPU inference image

Optional packaging, **not currently runtime verified**. Source `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `requirements-runtime.txt`, `src/smartpredict/deployment/healthcheck.py`. No Docker daemon result, image build, Compose startup, mount, container prediction, shutdown, image-layer secret scan, remote deployment, or production-ready claim. Phase 3 actual results in `reports/production_readiness/docker_runtime_verification.md`.

## Prerequisites / availability

Docker CLI + Compose + running **Linux Docker daemon**, available disk; Python version inside image independent local. Inspect first without printing secrets:

```powershell
docker --version
docker compose version
docker info
```

Do not interpret `docker compose config --quiet` as daemon/runtime success. No destructive Docker commands. Stop only containers created for testing. No removal of unrelated containers/images/volumes/data. No model artifact modification to make Docker work. No `docker system prune`, `docker volume rm`, `docker compose down -v`, `git clean`, artifact delete.

## Build

```powershell
docker build -t smartpredict-churn-api .
# or:
docker compose build
```

Actual `Dockerfile` multi-stage:

- `ARG PYTHON_MAJOR_MINOR=3.13`; `ARG PYTHON_IMAGE=mcr.microsoft.com/devcontainers/python@sha256:b4fbd7b45558b3b62ef2d19dd218261a14a11b4d1c5c2cd67236ecf3c8b3556d`.
- Python **3.13** image, saved artifact contract `3.13`; local `3.13.4`, digest-pinned image `PYTHON_VERSION=3.13.18`, not claiming local host version inside image.
- builder pip `25.3`, setuptools `83.0.0`, wheel `0.46.3`, no cache, `pip wheel --no-deps --no-build-isolation`, `COPY pyproject README src`, own package.
- runtime `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PIP_NO_CACHE_DIR=1`, `PIP_DISABLE_PIP_VERSION_CHECK=1`, `SMARTPREDICT_ENVIRONMENT=production`, `/app`, `/api/v1`, `8000`.
- `requirements-runtime.txt` explicit **fully pinned CPU-only**; `pip install --no-deps`; `XGBoost==3.1.2`, `scikit-learn==1.9.1`, `Pydantic==2.13.3`, FastAPI/Uvicorn actual pins; no Linux NVIDIA `nvidia-nccl-cu12`; no development, notebook, Optuna, SHAP, matplotlib, seaborn, test/lint, GitPython, NVIDIA. **No CPU-only Docker runtime actually verified here.**
- own wheel installed `--no-deps`, `/tmp` wheel removed, `pip`/setuptools/wheel uninstalled. No source caches.
- `COPY configs`, no `.streamlit`, no `.env`, no local secrets, no raw data, no `artifacts`; no dashboard. `README`, package source required only. `reports/docs` excluded. Model artifacts runtime.
- non-root `app`, UID10001/GID10001, no shell, `/app`, `app` chown, no unnecessary package removal claim. No `USER root`. Appropriate read-only artifact mounts recommended. No secret `RUN`, `ENV`, `ARG`, `COPY`, Dockerfile key, `docker history` key, `.env`. `.dockerignore` no secret context. **Actual image-layer scan NOT VERIFIED.**

## `.dockerignore`

Verified source inspection, excludes `.git`, `.gitignore`, `.github`, `.venv`, `venv`, `env`, `ENV`, `__pycache__`, `*.py[cod]`, `*.pyo`, `*.py.class`, caches, `build`, `dist`, `*.whl`, `*.egg-info`, `.eggs`, `notebooks`, `tests`, `data`, `*.csv`, `*.parquet`, `*.feather`, `*.db`, `*.sqlite`, `*.sqlite3`, `.env`, `.env.*`, `.streamlit`, `dashboard`, logs/temp/backups, dev-only `scripts`, `requirements-dev`, `reports`, `docs`, `artifacts`. `!.env.example` retains placeholder. Required `pyproject`, README, requirements-runtime, src, configs not excluded. `artifacts` not baked in. No actual build context archive scan in blocked environment. Static inspection not proof runtime.

## Environment / secrets

```text
SMARTPREDICT_ENVIRONMENT=production
SMARTPREDICT_API_HOST=0.0.0.0
SMARTPREDICT_API_PORT=8000
SMARTPREDICT_API_PREFIX=/api/v1
SMARTPREDICT_CONFIGS_DIR=/app/configs
SMARTPREDICT_ARTIFACTS_DIR=/app/artifacts
SMARTPREDICT_MODELS_DIR=/app/artifacts/models
SMARTPREDICT_REPORTS_DIR=/app/artifacts/reports
SMARTPREDICT_LOG_FORMAT=json
SMARTPREDICT_LOG_LEVEL=INFO
SMARTPREDICT_LOG_TO_FILE=false
SMARTPREDICT_ALLOW_UNAUTHENTICATED=false
SMARTPREDICT_API_KEY_HEADER=X-API-Key
```

`SMARTPREDICT_API_KEY=<inject-unique-secret>` required by Compose `${SMARTPREDICT_API_KEY:?...}`; actual value **not** in Dockerfile or rendered report. `SMARTPREDICT_API_KEY_HEADER=${SMARTPREDICT_API_KEY_HEADER:-X-API-Key}`. `SMARTPREDICT_API_PORT`, `SMARTPREDICT_HOST_MODELS_DIR`, `SMARTPREDICT_HOST_REPORTS_DIR`, `SMARTPREDICT_LOG_LEVEL`, `SMARTPREDICT_API_PREFIX` actual Compose. `SMARTPREDICT_HEALTHCHECK_URL` optional runtime health URL, `SMARTPREDICT_HEALTHCHECK_TIMEOUT_SECONDS`. `SMARTPREDICT_API_KEY` health uses header, not query. No secret in `docker compose config` output; use `--quiet`, no rendered secret print. Do not print environment with secret. `docker compose config --no-interpolate --quiet` known local syntax failure not runtime; `--quiet` actual no rendered output. Production secret manager; no `.env` real in repo; no key rotation claimed. `X-API-Key`, no unauthenticated production. `SMARTPREDICT_ALLOW_UNAUTHENTICATED` cannot be disabled in production. No dashboard Docker config. No Docker build arg real key.

## Artifacts / volumes

`artifacts` excluded from build; trusted local/read-only host artifacts. `artifacts/models`, `artifacts/reports`. Compose:

```yaml
volumes:
  - "${SMARTPREDICT_HOST_MODELS_DIR:-./artifacts/models}:/app/artifacts/models:ro"
  - "${SMARTPREDICT_HOST_REPORTS_DIR:-./artifacts/reports}:/app/artifacts/reports:ro"
```

Config mount not additional in current Compose; `/app/configs`. Required `best_model.joblib`, `preprocessing_pipeline.joblib`, `model_metadata.json`, `model_comparison.json`, `final_test_report.json`, dataset config, artifact integrity; Python/scikit-learn/XGBoost exact runtime matching. No model/preprocessor regeneration in container. No artifact modifications. `load_validated_bundle`. No artifact authenticity claim; secure trusted source/provenance external. Container cannot read local raw `data`, `.streamlit`, `.git`. No model downloading. `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`. No claim `:ro` alone proves model integrity.

## Compose

Actual service `api`, image `smartpredict-churn-api:optimized`, `container_name=smartpredict-api`, `restart=unless-stopped`, `build context=. dockerfile=Dockerfile`, environment above, port `${SMARTPREDICT_API_PORT:-8000}:${SMARTPREDICT_API_PORT:-8000}`, read-only artifact mounts, health. **No `dashboard`, Streamlit, or `frontend` service.** No separate Streamlit container claim. Current safe commands:

```powershell
# inject real key without printing it; do not commit .env
docker compose config --quiet
docker compose up -d
# actual health + authenticated prediction checks separately...
docker compose down
```

```powershell
docker compose up --build -d
docker compose logs api   # sanitize; never share secrets/customer data
docker compose stop api
docker compose down
```

`docker compose down` no `-v`. `docker compose build` + `up -d`. No health readiness claim before actual checks. No production remote. No automatic secret generation. No local user resource cleanup. No `.env` output. No `docker compose run` secret printing.

## Health

```powershell
python -m smartpredict.deployment.healthcheck
```

Container `HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3`, CMD `python -m smartpredict.deployment.healthcheck`. Actual `SMARTPREDICT_HEALTHCHECK_URL` default `http://127.0.0.1:8000/api/v1/health`, `X-API-Key` actual header from `SMARTPREDICT_API_KEY`, `SMARTPREDICT_API_KEY_HEADER`, timeout3, no secret output. `GET /api/v1/health`, `artifacts_ready=true`, `model_loaded`, `preprocessor_loaded`, `status=ok`. `/api/v1/status` **not readiness**. No key print. `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`. Actual container health **not verified blocked**.

Example external check (no value printed):

```powershell
$headers=@{ 'X-API-Key'=$env:SMARTPREDICT_API_KEY }
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health -Headers $headers
```

No secret in logs/screenshots. No production TLS claim. Container listens `0.0.0.0` internal; bind host appropriately externally. No WAF/network policy added. No external penetration test. No `docker compose` auto inference.

## Runtime verification checklist

1. `docker info` actual daemon.
2. inspect Docker/Python/dependency/artifact paths/user permissions/ports.
3. `docker build` actual; `docker compose build`; no `docker build --check` substitute.
4. inspect sanitized image layers for `.env`, `.streamlit`, keys, `.git`, data, artifacts secrets.
5. start actual Compose, capture sanitized logs.
6. model + preprocessor loads, no fit.
7. `GET /api/v1/health` correct key; no key/wrong key401; `X-API-Key`.
8. no readiness `/status`.
9. authenticated single valid/invalid.
10. authenticated batch ordered + max limits.
11. actual read-only artifact mount, no artifact write.
12. container healthcheck actual healthy.
13. safe logs no secrets/customer data.
14. graceful shutdown `docker compose down` only test containers, no volume removal.
15. Streamlit integration only if separate service actually added.

Current `docker info` blocked in [docker runtime verification](../reports/production_readiness/docker_runtime_verification.md). `docker compose config --quiet` syntax only not runtime. `docker compose config --no-interpolate --quiet` known invalid `too many colons`, not runtime. No claims in this document are substitutes for actual results.

## Remaining limitations / no license

No actual Docker runtime, image build, mounts, health, auth prediction, graceful shutdown, image secrets verified. No Docker production/TLS/resource limits/monitoring/rollback. No remote CI. No external pen test. No real key rotation. No `production-ready`. No license inferred. No artifact tracked claim. No `docs`/reports required runtime. `README` optional Docker not proof. See [security audit](../reports/production_readiness/final_security_audit.md).
