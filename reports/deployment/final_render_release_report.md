# Final Render Release Pre-Release Audit

**Date:** 2026-12-05
**Branch:** `main`
**Commit hash:** `039bcacfaab7f2192dcff225d8fd040fafb24d32`
**Push status:** **PUSHED** — `git push origin main`, exit `0`, no force-push, no history rewrite, no remote URL change, no secret output.
**Production readiness:** **not claimed**.

This report is generated after commit/push to record the real hash; it is not claimed to be part of commit `039bcac...`.

## 1. Git, origin, and release diff

- `git status --short`, `git branch --show-current`, `origin`, `git rev-parse HEAD`, and `git rev-parse` used; current branch `main`, existing `origin`, pushed `origin main`.
- Complete tracked diff plus untracked release files inspected. `git diff --check`, `git diff --cached --check`, `git diff --cached --name-only`, `git diff --cached --stat`, safe `git diff --cached --no-color` scanned.
- No `git reset`, `git clean`, checkout discard, stash, history rewrite, force-push, remote change, hook bypass, or destructive operation.
- Only release-relevant staged files committed; no blanket `git add -A`; unrelated pre-existing user work preserved; no secret, `.env`, `.streamlit/secrets.toml`, `.git`, dataset, `.venv`, cache, `dist`, `build`, `.egg-info`, generated image, original `artifacts`, or unnecessary generated output staged.
- No secret value, remote credential, customer value, or rendered remote URL printed. No no-key/no-secret claim based only on source; actual safe scans run.
- No serious security issue or missing deployment artifact found before commit/push.

## 2. Deployment artifacts and Docker inclusion

Exactly five required files, byte-for-byte unchanged, no retraining/regeneration/model or metric change:

1. `deployment/bundle/models/best_model.joblib`
2. `deployment/bundle/models/preprocessing_pipeline.joblib`
3. `deployment/bundle/models/model_metadata.json`
4. `deployment/bundle/reports/model_comparison.json`
5. `deployment/bundle/reports/final_test_report.json`

No `model_metadata.json.pre_contract.json`, `.gitkeep`, raw `data`, SQLite/Optuna, `artifacts/optimization`, plots, training cache, secrets, previous metadata, or unnecessary artifacts. Source `artifacts` remains unmodified.

Names match `configs/train.yaml`, `build_artifact_paths`, `BUNDLE_FILE_LABELS`, `CHECKSUMMED_LABELS`, and `load_validated_bundle`.

### `Dockerfile`

Inspected. Explicit:

```dockerfile
COPY configs ./configs
COPY deployment/bundle/models ./deployment/bundle/models
COPY deployment/bundle/reports ./deployment/bundle/reports
```

```text
SMARTPREDICT_MODELS_DIR=/app/deployment/bundle/models
SMARTPREDICT_REPORTS_DIR=/app/deployment/bundle/reports
SMARTPREDICT_CONFIGS_DIR=/app/configs
```

Destinations match actual loader. `configs/data.yaml` and `configs/train.yaml` included. No `COPY artifacts`; no artifacts generated in image; no raw data; no secret copied. `WORKDIR /app`. Non-root `app` UID10001/GID10001; `chown`; `USER app`; no `USER root`. CPU `requirements-runtime.txt`, pinned Python 3.13 digest image; no development stack. No actual image verification.

### `.dockerignore`

Inspected. No exclusion of `deployment/bundle`. `artifacts` exclusion does not exclude `deployment`. `.git`, `.env`, `.env.*`, `.streamlit`, `data`, caches, `.venv`, `dist`, `build`, `tests`, `notebooks`, `docs`, `reports`, `dashboard`, `*.whl`, `*.py[cod]`, `*.csv`, `*.sqlite*`, secrets excluded as applicable; `!.env.example` retains placeholder only. Required runtime paths not excluded. No `.streamlit` secret in build context. **Actual Docker build-context/image scan not run.**

### Compose distinction

`docker-compose.yml` inspected but not modified. Existing Compose explicitly uses `/app/artifacts/models` + `/app/artifacts/reports`, read-only `artifacts/models` + `artifacts/reports` mounts, and required `X-API-Key`. Those overrides remain; no claim Compose uses `/app/deployment`. `docker compose config --quiet` exit `0` with synthetic key, no rendered secret. **Compose runtime `NOT VERIFIED`.** No `docker compose down -v`.

## 3. Artifact integrity

Actual `load_validated_bundle` with `SMARTPREDICT_MODELS_DIR=deployment/bundle/models`, `SMARTPREDICT_REPORTS_DIR=deployment/bundle/reports`, `SMARTPREDICT_CONFIGS_DIR=configs`; no artifact output/customer output.

- source/copy byte comparison `PASS`, `5/5`.
- metadata schema `PASS`; bundle `2.0`, supported `1.0/2.0`, required sections `PASS`.
- Python `3.13.4` / `3.13`, exact `numpy`, `pandas`, `scikit-learn`, `joblib`, `xgboost` versions `PASS`.
- SHA-256 `verify_bundle_integrity`, `CHECKSUMMED_LABELS`, `algorithm=sha256`, required labels `PASS`.
- `joblib.load` model `PASS`; preprocessor `PASS`; `get_feature_names_out`, `n_features_in_`, `validate_loaded_objects` `PASS`.
- `selected_model=xgboost`; `feature_count=45`; `decision_threshold=0.46`; `read_decision_threshold` `PASS`.
- `artifact_copy_verification=PASS files=5`; `artifact_integrity=PASS`; `model_loading=PASS preprocessor_loading=PASS`; `feature_count=45 threshold=0.46 selected_model=xgboost`.
- no `fit` at inference; no threshold/model-parameter/model-metric changes; no test tuning.
- **Integrity != authenticity**; trusted artifact source/provenance/signing remains production requirement. No no-value/no-secret claim based on checksum.

## 4. `GET /health/live` and authentication

### Implemented public minimal liveness

```python
@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}
```

- `GET /health/live`, not `/api/v1/health/live`, not `/api/v1` router, no `SMARTPREDICT_API_PREFIX`.
- HTTP200 when app process serving route; exact `{"status":"ok"}`.
- `RequestGuardsMiddleware` exempts only `scope.path == "/health/live"`, `_PUBLIC_LIVENESS_PATH`; no other protected route exemption; `/api/v1/status` remains protected.
- No `X-API-Key`, key, artifact, `get_artifacts`, `app.state.artifacts`, model, preprocessor, filesystem, path, `model_name`, `metadata`, `detail`, internal exception, readiness details, or environment output. No artifact access.
- Public `GET` doesn't make `POST /health/live`, model inference, or `/api/v1` protected routes public.
- `SMARTPREDICT_ALLOW_UNAUTHENTICATED`, `hmac.compare_digest`, `X-API-Key`, `SMARTPREDICT_API_KEY_HEADER`, `SMARTPREDICT_API_KEY`, production key requirements unchanged; no authentication weakening.
- **Render Health Check Path:** `/health/live`, no key. `GET /api/v1/health` separately `X-API-Key`, protected `status`, `artifacts_ready`, `model_loaded`, `preprocessor_loaded`. `GET /api/v1/status` liveness not readiness. No `/api/v1/health` public.
- Existing `Dockerfile HEALTHCHECK` remains `python -m smartpredict.deployment.healthcheck`, `/api/v1/health`, `X-API-Key`; no protected-health replacement with `/health/live`.

### Tests

`tests/test_api/test_public_liveness.py`, `tests/test_deployment/test_healthcheck.py`; no tests removed/no warnings suppressed.

- public no key `200`, exact minimal body, artifact loader not called; invalid key on public liveness still `200`.
- protected `GET /api/v1/health`, `GET /api/v1/model/info`, `POST /api/v1/predict`, `POST /api/v1/predict/batch`: missing `X-API-Key` `401`, invalid `X-API-Key` `401`, `unauthorized`.
- existing production/no-key/wrong-key/no-unauthenticated/model-path tests remain.
- `PORT=18100`, `SMARTPREDICT_API_PORT=8000`, `PORT` + `/api/v1/health`, `build_parser`, `SMARTPREDICT_HEALTHCHECK_URL` logic tested; internal `X-API-Key` probe tests remain.
- focused **32 passed, 2 warnings**, plus full regression below.

## 5. `PORT`, host, actual local smoke

`python -m smartpredict.cli.serve`, `SMARTPREDICT_API_HOST`, `--host 0.0.0.0`, `SMARTPREDICT_API_PORT`, `PORT`, explicit `--port`, `api_port` `1..65535`, no `--reload` production. `serve` uses `os.environ["PORT"] or settings.api_port` for `--port` default; explicit `--port` wins. `Settings.healthcheck_target` uses `PORT` or `api_port`, host `127.0.0.1` for `0.0.0.0`, `/api/v1/health`, `SMARTPREDICT_HEALTHCHECK_URL` override, `X-API-Key`, no key query/output.

`Settings.healthcheck_target` `PORT`, `SMARTPREDICT_API_PORT`, `SMARTPREDICT_HEALTHCHECK_URL`, `SMARTPREDICT_API_PREFIX`, `SMARTPREDICT_HEALTHCHECK_TIMEOUT_SECONDS`, `SMARTPREDICT_API_KEY`, `SMARTPREDICT_API_KEY_HEADER`. `python -m smartpredict.deployment.healthcheck` `X-API-Key`. `CMD` `python -m smartpredict.cli.serve`, `SMARTPREDICT_API_HOST=0.0.0.0`, `EXPOSE8000`, `PORT` not `EXPOSE`-fixed. No `PORT` secret.

Actual local production-like smoke, synthetic key outside repo, exact bundle env, no secret output; created process stopped:

```text
PORT=18100 host=0.0.0.0
GET /health/live no key -> 200 {"status":"ok"}
GET /api/v1/health no key -> 401
GET /api/v1/health wrong X-API-Key -> 401
GET /api/v1/health valid X-API-Key -> 200
python -m smartpredict.deployment.healthcheck -> exit 0
```

Earlier actual local `PORT=18100`, `0.0.0.0`, protected `401/200/401`, `Streamlit200`, `X-API-Key`, no output key. **Not Docker or remote Render evidence.**

## 6. Docker validation status: `BLOCKED`

No actual Docker image/runtime verification performed. No `docker build`, `docker compose build/up`, `docker run`, `docker inspect`, `docker history`, `docker scout/sbom`, actual image-layer secret scan, actual `PORT`, non-root, artifact, health, prediction, shutdown, or log verification.

Actual:

```powershell
docker info --format '{{.ServerVersion}}'
```

exit **1**:

```text
error during connect: Get "http://%2F%2F.%2Fpipe%2FdockerDesktopLinuxEngine/v1.51/info": open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
```

Docker CLI available but no running `desktop-linux` daemon. `docker compose config --quiet` exit `0`, synthetic key no output, **syntax only**. `docker compose config --no-interpolate --quiet` known `too many colons`, not runtime. No `docker compose` no-op `--health`. No `docker compose down -v`.

Source-only `PASS` for `PORT`, `0.0.0.0`, `USER app`, `COPY`, `.dockerignore`, artifact paths, protected auth, and `HEALTHCHECK`; actual Docker `NOT VERIFIED`. No `Render Free` actual. No production ready.

## 7. `PORT` + Render `SMARTPREDICT_API_PORT`

Render Docker `PORT` platform-injected; `CMD` uses `0.0.0.0`; no `PORT` manual/secret; `SMARTPREDICT_API_PORT` optional fallback only, explicit `--port` override. `SMARTPREDICT_API_HOST=0.0.0.0`. `EXPOSE 8000`. `SMARTPREDICT_API_PREFIX=/api/v1`. `PYTHON_VERSION=3.13.4`. `SMARTPREDICT_ENVIRONMENT=production`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, `SMARTPREDICT_API_KEY_HEADER=X-API-Key`, `X-API-Key`, `SMARTPREDICT_API_KEY`, `SMARTPREDICT_LOG_*`, `SMARTPREDICT_MAX_*`, `SMARTPREDICT_MODELS_DIR`, `SMARTPREDICT_REPORTS_DIR`, `SMARTPREDICT_CONFIGS_DIR`. `PORT` not `SMARTPREDICT_API_PORT`; `SMARTPREDICT_HEALTHCHECK_URL` optional protected-health. No key in URL. No `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true`.

## 8. Regression testing

Actual `python -B`, no warning suppression, no test removal, no model/metric changes:

```text
python -B -m pytest -q
305 passed, 5 warnings in 34.54s; exit 0

python -B -m pytest dashboard/tests -q
32 passed, 1 warning; exit 0

python -B -m pytest tests/test_documentation.py -q
3 passed, 1 warning; exit 0

python -B -m ruff check --no-cache .
All checks passed!; exit 0

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 82 source files; exit 0
```

Artifact validation commands exit `0`. Warnings retained: `PytestRemovedIn10Warning` `CallSpec2→CallSpec` pytest10, `StarletteDeprecationWarning` `httpx2`, Optuna `ExperimentalWarning`/`UserWarning`, `use_container_width`, Git CRLF notices. No `noqa`/`filterwarnings` addition. No hidden `ResourceWarning` claim.

### Secret scan

No actual secret values printed. Custom scanner `git ls-files`, `git rev-list`, `git ls-tree`, `git cat-file`, safe findings only path/category/tracked/distribution/remediation. `working_tree_findings=0`, `history_findings=0`, `history_commits`, `history_blobs_scanned`, local `.env`/`.env.local` absent, `.streamlit/secrets.toml` present untracked unprinted; `.env.example`, `.streamlit/secrets.toml.example` placeholders. **Staged `0` secret findings, 15 files.** No `X-API-Key` value, `SMARTPREDICT_API_KEY`, token, private key, `.streamlit`, `.env`, `.git`, data, `.venv`, cache, generated artifacts. No external `gitleaks` claim; no remote history check after push claimed. No production-ready.

## 9. Streamlit Community Cloud configuration

No remote app, but source/docs verified. `dashboard/app.py`, `dashboard/requirements.txt`, Python3.13.4; `streamlit`, `httpx==0.28.1`, `pandas`, `pytest`, no ML training stack; no `smartpredict`, `joblib`, `xgboost`, `scikit-learn`, `optuna`, `shap`, `fastapi`, `uvicorn`, no artifacts; `dashboard_import=PASS`, `streamlit_http=200`, `dashboard tests`. `Streamlit → HTTPX → FastAPI → SmartPredict Core`, server-side `st.secrets`, no `X-API-Key` browser/key output, `verify_tls=true`, no redirects, `SMARTPREDICT_ALLOW_UNAUTHENTICATED` no bypass.

Server secrets, no actual values:

```toml
SMARTPREDICT_API_BASE_URL = "https://YOUR-RENDER-SERVICE.onrender.com"
SMARTPREDICT_API_PREFIX = "/api/v1"
SMARTPREDICT_API_KEY = "<same-unique-key-as-Render>"
SMARTPREDICT_API_KEY_HEADER = "X-API-Key"
SMARTPREDICT_CONNECT_TIMEOUT = 5.0
SMARTPREDICT_READ_TIMEOUT = 30.0
```

`SMARTPREDICT_API_BASE_URL` no trailing `/api/v1`; `X-API-Key` same; no `.streamlit/secrets.toml` committed; `.streamlit/secrets.toml.example` placeholder. No `SMARTPREDICT_MODELS_DIR`. No `SMARTPREDICT_ALLOW_UNAUTHENTICATED`. No remote `Streamlit Community Cloud` claim.

## 10. Remaining deployment blockers / manual actions

1. Start Docker daemon to perform `BLOCKED` image/Compose/artifact/secret/runtime checks.
2. Actual `Render Free Dockerfile` build/start, `Render Health Check Path=/health/live`, inject secret unique `SMARTPREDICT_API_KEY`, match Streamlit `X-API-Key`, verify `PORT`, `0.0.0.0`, non-root, artifacts, `/api/v1/health`, `X-API-Key`, protected endpoints, no secret logs, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, no `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true`,
3. Actual `Streamlit Community Cloud`, `dashboard/app.py`, `dashboard/requirements.txt`, Python3.13.4, `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_PREFIX`, `SMARTPREDICT_API_KEY`, `X-API-Key`, timeouts, remote HTTPS
4. Verify no real key was exposed; rotate manually if shared; `X-API-Key`
5. Production TLS/WAF/network/rate limiting/monitoring/artifact signing/load/fairness/security review remain. No production ready.
