# SmartPredict Final Operational Verification

**Date:** 2026-12-05  
**Environment:** Windows, Python 3.13.4, local execution, no remote CI, no Docker daemon  
**Scope:** Operational verification only; no project redesign, retraining, threshold change, warning suppression, commit, or push.  
**Locked inference choice:** XGBoost artifacts unchanged; decision threshold **0.46**; no tuning against final test.  
**Authentication:** `X-API-Key` preserved; no authentication weakening; no credential values are recorded here.  
**Pipeline:** `Streamlit → HTTPX Client → FastAPI → SmartPredict Core` preserved.

This document does **not** declare SmartPredict production-ready. **Production readiness: `NOT VERIFIED`.** Docker runtime, remote CI, real-secret rotation, secrets in real image layers, and external penetration testing remain outside the verified evidence.

## Component status summary

Every component has exactly one status from `VERIFIED`, `PARTIALLY VERIFIED`, `NOT VERIFIED`, `NOT IMPLEMENTED`, or `BLOCKED`.

| Component | Status | Evidence / limitation |
|---|---|---|
| Real secrets not tracked in Git | VERIFIED | `git ls-files` inspection plus tracked-content scan for the local key; no values printed. |
| Local secret preservation | VERIFIED | `.streamlit/secrets.toml` exists, remains ignored/untracked, and was not read into output or modified; no `.env` or credential changes. |
| Placeholder-only example configuration | VERIFIED | `.streamlit/secrets.toml.example` uses `replace-with-a-unique-ascii-secret`; `.env.example` remains the exception to env ignore rules. |
| Wheel secret/artifact exclusion | VERIFIED | `smartpredict-0.1.0-py3-none-any.whl`, 65 members; no secret, local-key, data, artifact, dashboard, Git, cache, or model payload match. |
| Docker build-context exclusion | VERIFIED | `.dockerignore` static inspection; relevant secrets/data/artifacts/contexts excluded. |
| Secrets absent from actual Docker image layers | NOT VERIFIED | Docker daemon unavailable; no image was built or layer-scanned. |
| Real-secret rotation / non-exposure assurance | NOT VERIFIED | Local key presence and untracked status verified; ownership, realness, sharing, prior exposure, and rotation require human confirmation. |
| GitHub Actions workflow syntax | VERIFIED | `.github/workflows/ci.yml` parsed as YAML; Python 3.13, dependencies, all required checks, and `actionlint`-style structure asserted. `actionlint` itself was not installed. |
| GitHub Actions dependency installation | PARTIALLY VERIFIED | Required pinned install commands inspected; local Python 3.13.4 environment executed checks, but CI did not install dependencies in this run. |
| Local CI-equivalent quality checks | VERIFIED | All six required local gates passed; documentation tests included in full core test run. |
| Remote GitHub Actions execution | NOT VERIFIED | `gh` unavailable; no repository access or GitHub credentials used; no remote workflow result inspected or claimed. |
| Separate Streamlit CI | NOT IMPLEMENTED | CI has core and dashboard tests, not a separate Streamlit deployment/browser CI job. |
| Docker image build | BLOCKED | `docker info` exit 1; Docker Desktop Linux engine unavailable; no `docker build` executed. |
| Docker Compose stack runtime | BLOCKED | No daemon; no containers started; no Compose runtime result. |
| Docker artifact mounts / environment / auth / health / predictions / shutdown | NOT VERIFIED | No container execution; local FastAPI evidence is not Docker evidence. |
| Docker Compose configuration syntax | VERIFIED | With a synthetic API key in environment, `docker compose config --quiet` exit 0; no rendered secret output. |
| Separate Streamlit Docker service | NOT IMPLEMENTED | No such service was added or claimed. |
| Actual local FastAPI + authenticated API integration | VERIFIED | Real Uvicorn/FastAPI backend on `127.0.0.1:18000`; auth and health checks passed. |
| Streamlit full browser end-to-end | VERIFIED | Real Streamlit app and Chromium; Overview, Customer, Model Information, Batch, invalid inputs, multi-chunk failure, alignment, and CSV download passed. |
| Atomic middle-chunk failure handling | VERIFIED | Temporary proxy injected HTTP 500 on chunk 2; `Some atomic chunks failed.`, no complete-success claim, successful subset retained, failed-chunk rows excluded. |
| Download CSV correctness | VERIFIED | Safe six-column CSV; 3 successful rows; original indices `0,1,4`; identifiers aligned; finite probabilities; threshold `0.46`; 262 downloaded bytes in browser test. |
| Secret/customer-data log scan | VERIFIED | Browser log scan and server/proxy log scan clean for secret markers and synthetic customer markers; no matching values printed. |
| Optuna resource lifecycle | VERIFIED | Real pinned Optuna 5.1.0 SQLite; no double close; no premature close; exception cleanup; repeated runs; no `ResourceWarning`; `-W error::ResourceWarning` focused run. |
| Optuna pinned-version compatibility | PARTIALLY VERIFIED | Verified on Python 3.13.4 + `optuna==5.1.0`; private internals require regression tests on any Optuna upgrade. No supported public `Study.close` exists in this version. |
| Final six quality gates | VERIFIED | Final clean pass after last source change; results below. |
| Branch coverage measurement | VERIFIED | 83%; 4017 statements, 601 missed, 810 branches, 190 partial branches. |
| Locked XGBoost model unchanged | PARTIALLY VERIFIED | No training command run and no model artifact edit; threshold `0.46` observed in API/CSV output. No fresh independent artifact-hash comparison in this phase. |
| External penetration test | NOT VERIFIED | No external test performed. |
| Production readiness | NOT VERIFIED | Blocking Docker/remote-CI limitations and explicit human actions remain. |

## Required commands, actual results, and exit codes

PowerShell working directory: `C:\Users\BARTARCCC\Desktop\Customer Churn Prediction`.

### Phase 6 — final quality gates

The following exact commands were executed in this order after the last source change. All shell invocations returned **exit code 0**.

```powershell
python -B -m pytest -q
# 299 passed, 5 warnings in 32.96s

python -B -m pytest dashboard/tests -q
# 32 passed, 1 warning in 1.22s

python -B -m ruff check --no-cache .
# All checks passed!

python -B -m mypy --config-file pyproject.toml
# Success: no issues found in 82 source files

python -B -m compileall -q src tests dashboard
# no output; exit 0

python -m build --wheel --no-isolation
# Successfully built smartpredict-0.1.0-py3-none-any.whl; exit 0
```

An initial Ruff run during verification found `E501` in newly added test code. It was corrected; the final Ruff run above passed. A second `E501` introduced by nesting in `study.py` was likewise corrected before the final clean pass. No pre-existing test was removed and no warning was suppressed.

### Additional lifecycle and coverage checks

```powershell
python -B -m pytest tests/test_optimization/test_study.py tests/test_optimization/test_optimization_pipeline.py -q -W error::ResourceWarning
# exit 0; 12 passed, 4 warnings; no ResourceWarning; warnings not hidden

python -B -m pytest -q --cov=smartpredict --cov-report=term
# exit 0; 299 passed, 5 warnings; total 83%
# Stmts 4017; Miss 601; Branch 810; BrPart 190

python -B -m pytest -q --cov=smartpredict --cov-report=term-missing
# exit 0; 299 passed, 5 warnings; total 83%; detailed missing lines emitted

git diff --check
# exit 0; no whitespace-error report; existing CRLF conversion notices emitted
```

`-W error::ResourceWarning` promotes `ResourceWarning`; it does not suppress it. No `warnings.filterwarnings`, `simplefilter`, `PYTHONWARNINGS`, warning exclusion, `-W ignore`, or `ResourceWarning` suppression was added.

### Phase 4 — actual browser command

```powershell
$env:PYTHONUTF8 = '1'
python -B C:\Users\BARTARCCC\AppData\Local\Temp\smartpredict-streamlit-e2e\e2e.py
```

**Exit code 0. Actual output:**

```text
PLAYWRIGHT_RESULTS overview,single_valid,single_invalid,model_information,batch_middle_chunk_failure,download,batch_duplicate_invalid,batch_missing_column_invalid
PAGE_LOG_COUNT 4
SECRET_SCAN clean
DOWNLOAD_BYTES 262
```

A separate `csv.DictReader` verification returned:

```text
DOWNLOAD_CSV rows=3 input_indices=0,1,4 identifiers_aligned=yes threshold=0.46 finite_probabilities=yes failed_chunk_rows=excluded
```

Temporary `DOWNLOAD_COUNT`, `BATCH_BODY`, and `raise SystemExit(0)` debug statements were removed. Temporary services use a synthetic non-production key outside repository secrets. The temporary proxy resets chunk counting on restart; middle-chunk injection is chunk index/call 2. No temporary browser artifacts were added to the repository.

### Phase 1 — safe inspection and scans

The following were inspected without printing secret values:

- `.gitignore`
- `.dockerignore`
- `.streamlit/secrets.toml` (presence/key checks only)
- `.streamlit/secrets.toml.example`
- `.env.example` (not a secret-value inspection)
- Git-tracked file list
- Git ignore status / `git check-ignore`
- built wheel member names and payload bytes
- Docker build-context exclusion rules

Safe commands included:

```powershell
git ls-files
git ls-files -- '.env' '.env.*' '.streamlit/secrets.toml' '*secrets*'
git check-ignore -v '.streamlit/secrets.toml' '.env' '.env.local'
git diff --check
```

A local verification script used `git ls-files -z`, `tomllib`, `pathlib`, and `zipfile.ZipFile`. It printed only safe counts/status. Actual safe result:

```text
tracked_real_secret_names=0
tracked_local_api_key_value_matches=0
streamlit_local_secret_preserved=true
streamlit_local_secret_tracked=false
local_api_key_printed=no
wheel=smartpredict-0.1.0-py3-none-any.whl
wheel_members=65
wheel_forbidden_paths=0
wheel_local_secret_matches=0
```

`git diff --check` emitted Git's existing **CRLF conversion notices** on Windows for many files. It reported no whitespace errors. No line-ending rewriting was performed.

### Phase 2 — CI inspection and syntax validation

Inspected `.github/workflows/ci.yml`, `requirements-dev.txt`, `requirements.txt`, `requirements-runtime.txt`, `dashboard/requirements.txt`, `pyproject.toml`, and package installation. Local YAML validation command returned exit 0 with `workflow_yaml_ok`, Python `3.13`, `Quality (Python 3.13)`, and required steps present.

```powershell
Get-Command gh -ErrorAction SilentlyContinue
# no result; gh unavailable

Get-Command actionlint -ErrorAction SilentlyContinue
# no result; actionlint unavailable
```

No GitHub workflow dispatch, `gh run`, remote log inspection, `npx actionlint`, or external CI invocation was performed. Local commands are **not** represented as remote CI evidence.

### Phase 3 — Docker availability

```powershell
docker info --format '{{.ServerVersion}}'
```

**Exit code 1. Actual error:**

```text
error during connect: Get "http://%2F%2F.%2Fpipe%2FdockerDesktopLinuxEngine/v1.51/info": open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
```

No Docker build, image inspection, image-layer scan, Compose container startup, mount test, container authentication test, container health test, container prediction, or shutdown test was executed.

Previously safe local Compose syntax checks in this project, repeated inspection here, are not runtime verification:

```powershell
docker compose config --quiet
# exit 0 with synthetic API key in environment; quiet output

docker compose config --no-interpolate --quiet
# exit 1; invalid spec: ...too many colons; this is not Compose runtime verification
```

`--no-interpolate` is not a substitute for `docker compose config --quiet`. No secret values are included in the error evidence. `.dockerignore` findings are static only; **secrets in actual image layers remain `NOT VERIFIED`**.

## 1. Commands executed

All commands above are listed by phase. Additional actual checks included:

```powershell
python -c "import optuna,sys; print('python',sys.version.split()[0]); print('optuna',optuna.__version__)"
# python 3.13.4; optuna 5.1.0; exit 0

python -m playwright --version
# previously verified Playwright 1.59.0; Chromium 147.0.7727.15; chromium-1217; headless shell present

python -m playwright install --dry-run chromium
# browser locations/download metadata inspected; no assumption of a working Docker browser

python -c "... yaml.safe_load ... jobs.quality assertions ..."
# workflow_yaml_ok; python=3.13; core_dashboard_docs_ruff_mypy_compileall=present; exit 0
```

Direct HTTPX checks against the real local backend:

```powershell
GET http://127.0.0.1:18599
# Streamlit HTTP 200

GET http://127.0.0.1:18000/api/v1/health
# no key: 401; wrong key: 401; configured X-API-Key: 200

GET http://127.0.0.1:18000/api/v1/health
# header name: X-API-Key; value intentionally not shown

GET http://127.0.0.1:18001/api/v1/limits
# HTTP 200; max_batch_records=2

GET http://127.0.0.1:18000/api/v1/schema
# HTTP 200; 21 declared fields; schema-driven forms use backend contract
```

No `/api/v1/status` readiness claim is made. `/api/v1/health` is the authenticated readiness/health endpoint. `/api/v1/status` is not substituted for it.

No `docker build`, Docker push, model training, final-test tuning, `git reset`, `git clean`, checkout discard, stash, commit, push, secret rotation, secret-file overwrite, test removal, artifact deletion, or warning suppression command was executed.

## 2. Actual command exit codes

| Command / operation | Exit code | Result |
|---|---:|---|
| `python -B -m pytest -q` | 0 | 299 passed; 5 warnings |
| `python -B -m pytest dashboard/tests -q` | 0 | 32 passed; 1 warning |
| `python -B -m ruff check --no-cache .` | 0 | all checks passed |
| `python -B -m mypy --config-file pyproject.toml` | 0 | no issues in 82 source files |
| `python -B -m compileall -q src tests dashboard` | 0 | no output |
| `python -m build --wheel --no-isolation` | 0 | wheel built; 65 members |
| `python -B -m pytest ... -W error::ResourceWarning` | 0 | 12 passed; 4 unrelated warnings; no ResourceWarning |
| `python -B -m pytest -q --cov=smartpredict --cov-report=term` | 0 | 299 passed; 83%; 5 warnings |
| `python -B -m pytest -q --cov=smartpredict --cov-report=term-missing` | 0 | 299 passed; 83%; 5 warnings |
| workflow YAML validation | 0 | `workflow_yaml_ok`; Python 3.13 |
| `docker compose config --quiet` | 0 | no rendered output; synthetic key in child environment |
| `docker compose config --no-interpolate --quiet` | 1 | known `invalid spec ... too many colons`; not runtime |
| `docker info --format '{{.ServerVersion}}'` | 1 | Docker Desktop Linux engine not found; `BLOCKED` |
| Playwright E2E script | 0 | 8 workflow results; clean log scan; 262-byte download |
| CSV download verification | 0 | 3 rows; indices `0,1,4`; identifiers aligned; threshold `0.46` |
| `GET /api/v1/health` without key | HTTP 401 | command exit 0 when inspected with HTTPX; auth denied |
| `GET /api/v1/health` wrong key | HTTP 401 | command exit 0 when inspected with HTTPX; auth denied |
| `GET /api/v1/health` configured key | HTTP 200 | command exit 0; authenticated health passed |
| `GET /api/v1/schema` configured key | HTTP 200 | command exit 0; 21 fields |
| `GET /api/v1/limits` configured key | HTTP 200 | command exit 0; `max_batch_records=2` |
| safe Git scan | 0 | no tracked secret names or local-key match |
| safe wheel scan | 0 | no forbidden paths or local-key match |
| `git diff --check` | 0 | no whitespace error; CRLF notices retained |
| `gh ...` | not executed | `gh` unavailable; remote CI `NOT VERIFIED` |
| `actionlint ...` | not executed | `actionlint` unavailable; YAML parsed instead |

“Command exit 0 when inspected with HTTPX” distinguishes the shell command's success from the HTTP status returned by the API. No failed shell operation is relabeled as passed.

## 3. Test results

### Final core test run

- **299 passed**, **5 warnings**, **0 failed**, exit **0**.
- `tests/test_documentation.py` is part of `testpaths=["tests"]`; no separate remote documentation CI run occurred.
- Added focused lifecycle tests increased the prior 295-test total to 299 in this phase.

### Final dashboard test run

- **32 passed**, **1 warning**, **0 failed**, exit **0**.
- `python -B -m pytest dashboard/tests -q`.
- Dashboard chart fix: `histogram["probability_bin"] = histogram["probability_bin"].astype(str)` before `st.bar_chart`, converting `pd.Interval` values to strings. Original `SchemaValidationError` was observed and resolved; no warning hidden.

### Focused Optuna test run

- **12 passed**, **4 warnings**, **0 failed**, exit **0**.
- `-W error::ResourceWarning` active.
- No `ResourceWarning` observed; no repeated/full `ResourceWarning` in full core runs.

### Coverage run

- **299 passed**, **5 warnings**, **83%**, exit **0**.
- `smartpredict` branch coverage; 4017 statements, 601 missed, 810 branches, 190 partial branches.
- This is measured coverage, not a production-readiness threshold or claim.

## 4. Docker build and runtime results

**Docker image build: `BLOCKED`.**  
**Docker Compose runtime: `BLOCKED`.**  
**Runtime artifact/auth/health/prediction/shutdown verification: `NOT VERIFIED`.**  
**Actual image-layer secret verification: `NOT VERIFIED`.**  
**Separate Streamlit service: `NOT IMPLEMENTED`.**

The `docker info` command exited **1** with `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.`. No image was built, no container was started, and no artifact mounts were verified. No model or artifact was modified to work around Docker. Compose `--quiet` syntax success does not upgrade runtime status. Static `.dockerignore` inspection does not prove actual layer contents.

Until Docker is available, the following remain unexecuted:

1. Actual `docker build`.
2. Compose build and startup.
3. Read-only artifact mounts and artifact integrity inside container.
4. Container environment/auth configuration without secret exposure.
5. Container `GET /api/v1/health` with configured `X-API-Key`.
6. Container authenticated single prediction.
7. Container authenticated batch prediction.
8. Graceful shutdown/resource cleanup.
9. Image-layer secret scan.
10. Container logs scan for secrets/customer data.
11. Actual Docker healthcheck execution.
12. Separate containerized Streamlit verification, if required.

## 5. CI execution results

**Workflow syntax: `VERIFIED`. Remote CI: `NOT VERIFIED`.**

- Python **3.13**; `ubuntu-latest`; `Quality (Python 3.13)`.
- `actions/checkout@v4`; `actions/setup-python@v5`; `permissions: contents: read`.
- Dependency cache keys include `requirements.txt`, `requirements-dev.txt`, `dashboard/requirements.txt`.
- Installs `requirements-dev.txt`, then `dashboard/requirements.txt`, then `pip install --no-deps -e .`.
- Byte-compiles `src tests dashboard`.
- Runs `python -m ruff check --no-cache .`.
- Runs `python -m mypy --config-file pyproject.toml`.
- Runs `python -m pytest -q -p no:cacheprovider`.
- Runs `python -m pytest dashboard/tests -q -p no:cacheprovider`.
- Runs `python -m pytest tests/test_documentation.py -q -p no:cacheprovider`.
- Local `python -B`/`--no-cache` variants and `pytest` cache disabling preserve the same checks; `python -B` does not replace CI `compileall`.
- `PyYAML.safe_load` parsed the workflow and assertions verified every required job/step. `actionlint` was unavailable.
- `gh` unavailable; no GitHub remote, repository access, token, workflow dispatch, run ID, or remote log was used. **No GitHub Actions result is fabricated.**
- Remote documentation tests in CI are configured but not remotely executed here; local full core and documentation tests passed.
- **Separate Streamlit CI/Docker CI: `NOT IMPLEMENTED`.**

## 6. Dashboard interaction results

**Actual Chromium + actual local FastAPI: `VERIFIED`.** This is not AppTest-only, HTTP-only, or manual claim.

- Playwright **1.59.0**; Chromium **147.0.7727.15**; `chromium-1217`; headless shell available.
- Streamlit `1.68.0`; app loaded on `127.0.0.1:18599`; HTTP 200.
- `PYTHONUTF8=1`; `PYTHONPATH` points at repository; temporary Streamlit secrets outside repository; `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`.
- Backend `127.0.0.1:18000`; temporary authenticated proxy `127.0.0.1:18001`.
- `SMARTPREDICT_MAX_BATCH_RECORDS=2`; `SMARTPREDICT_API_KEY_HEADER=X-API-Key`.
- `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_PREFIX=/api/v1`, `X-API-Key`, `SMARTPREDICT_API_KEY`, timeouts used; no key printed.
- `Streamlit → HTTPX Client → FastAPI → SmartPredict Core` unchanged.

### Overview

- Page opened; title `SmartPredict Customer Churn`.
- Authenticated connectivity and `Operational limits` rendered.
- Backend schema/limits/health shown only through existing safe UI.

### Customer Prediction

- Valid customer submitted through actual form.
- `Positive-class churn probability` rendered; API result consumed; `POST /predict` previously observed and full-browser result inspected.
- `AUDIT-SINGLE` was a synthetic ID; no customer-data value is reproduced.
- Invalid customer data (empty required `customerID`) produced a safe UI alert and no false successful prediction.
- `No Churn` and `Churn` remain possible outputs; no assertion of a particular statistical class in this run.
- Threshold displayed/used is **0.46**; no threshold edit.
- Strict validation remains server-side; browser validation is not treated as security.

### Model Information

- `Safe public metadata` rendered.
- Model type `xgboost` rendered.
- No unsafe artifact path, secret, customer row, or raw artifact is exposed.
- No calibration or model-performance production claim added.

### Batch Prediction

- Actual valid CSV uploaded through browser file input.
- Valid CSV requires **multiple chunks** because `SMARTPREDICT_MAX_BATCH_RECORDS=2`.
- Five synthetic rows split into atomic chunks; no row silently dropped.
- Temporary proxy returns HTTP 500 on middle chunk call `current == 2`.
- `Some atomic chunks failed.` rendered.
- No `All 5 records processed successfully` or equivalent complete-success claim.
- `Total uploaded records`, successful/failed counts, and successful-only chart handling retained.
- `histogram["probability_bin"]` cast to `str`; no `pd.Interval` JSON/schema error.
- **Download predictions CSV** emitted a real browser download; saved as `downloaded.csv` in temporary output.
- Safe app download filename is `predictions.csv`; browser target `downloaded.csv` was explicitly saved.
- CSV header: `customer_id,input_index,prediction,churn_label,churn_probability,decision_threshold`.
- Successful subset only: original indices `0,1,4`; failed middle-chunk indices `2,3` absent.
- Customer identifiers align with original source rows; no failed record receives a fabricated prediction.
- Rows remain input-ordered; probabilities finite `[0,1]`; labels `0/1`; threshold `0.46`.
- 262 bytes in actual browser download; independent CSV re-read passed.
- Formula-injection-safe CSV cells; no secrets/paths in downloaded CSV.
- Invalid CSV duplicate identifier rejected with safe UI alert.
- Invalid CSV missing required column rejected with safe UI alert.
- No incomplete batch presented as fully successful.

### Logs and data handling

- `PAGE_LOG_COUNT=4`; `SECRET_SCAN=clean`.
- Separate automated scan of Streamlit API/proxy/Streamlit output and error logs found no configured-key marker, API-key name, template key, or synthetic customer marker.
- No real secret or customer-data value is included in this report.
- Streamlit `use_container_width` deprecation warnings retained; not suppressed.
- No customer data added to repository or logs by verification changes.
- E2E inputs/outputs are temporary outside repository; synthetic data only.

## 7. API integration results

**Actual local API integration: `VERIFIED`.** No Docker API claim.

- FastAPI `0.165.0`; Uvicorn real process; `SmartPredict` core real artifacts.
- `GET /api/v1/health`: no key **401**; wrong key **401**; configured `X-API-Key` **200**.
- `GET /api/v1/schema`: **200**, 21 fields.
- `GET /api/v1/limits`: **200**, `max_batch_records=2`, limits rendered.
- `GET /api/v1/status`: **not** treated as readiness; authenticated `/api/v1/health` used.
- Correct `X-API-Key` forwarded by Streamlit HTTPX client and temporary proxy; no key in URL/logs/report.
- `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`; no authentication weakening.
- Customer Prediction uses `POST /predict`; batch uses authenticated `POST /api/v1/predict/batch` through `SmartPredictApiClient` and atomic chunks.
- Single valid prediction succeeded; invalid customer rejected.
- Multi-chunk valid batch succeeded for chunks 1 and 3; injected middle-chunk API **500** handled as `Some atomic chunks failed.`.
- No incomplete output labeled full success; no failed row receives prediction; output retains source identifiers/index and `0.46`.
- Invalid duplicate-ID and missing-column CSV rejected before incomplete success.
- `max_request_bytes=1000000`, `max_batch_records=1000` defaults and strict schema validation unchanged; local E2E uses `max_batch_records=2`.
- Safe API errors, `X-API-Key`, request guards, artifact loading, and threshold behavior unchanged.
- Previously independently verified ML result remains context, not a new retraining result: locked `n=1057`, confusion `[[687,89],[129,152]]`, saved threshold `0.46`; no new sealed test was created or tuned.

## 8. Optuna resource lifecycle findings

**Optuna pinned version actually executed:** `optuna==5.1.0`; requirement preserved.  
**Python:** 3.13.4.  
**Lifecycle status: `VERIFIED` for pinned version; private-internals compatibility `PARTIALLY VERIFIED`.**  
**No `ResourceWarning` observed; no warnings suppressed.**

### Implemented minimal remediation

1. `src/smartpredict/optimization/study.py` — `StudyResult.close()` now has a `_closed` flag and returns immediately on repeated calls. First call invokes `close_optuna_storage`; `_closed` set only after best-effort cleanup. Repeated `result.close()` cannot invoke `scoped_session.remove()` / `engine.dispose()` twice through `StudyResult`.
2. `close_optuna_storage` inspects `study._storage`, then `storage._backend`, and for each available owner calls `remove_session()` and `engine.dispose()`. Unsupported owners are skipped. Pre-existing `contextlib.suppress(Exception)` protects best-effort cleanup from masking optimization/pipeline results; it is **not warning suppression** and no new warning filter was introduced.
3. `run_optimization` wraps its full body in `try/except BaseException`. On any error it calls `close_optuna_storage(study)` once and re-raises unchanged. Successful return is not closed prematurely; caller owns `StudyResult.close`.
4. Ordinary `study.optimize` exceptions retain conversion to `OptimizationError("Optuna optimization stopped unexpectedly: ...")`.
5. Optuna trial failures remain `catch=(Exception,)`, retained as failed trials, and do not abort until completed-trial checking. No completed trial raises `OptimizationError`, closes once, and no `StudyResult` is returned.
6. `src/smartpredict/optimization/pipeline.py` — `run_optimization_pipeline` uses `try/finally`. `study_result` starts `None`; `finally` calls `study_result.close()` if assigned.
7. Pipeline `finally` executes on later-stage exceptions, including artifact/plotting/metadata errors and `BaseException`, not just successful return. It is not a second unconditional close and does not close before reads.
8. `run_optimization` closes itself on error before pipeline can assign `study_result`; pipeline `study_result` remains `None`, preventing double close. `StudyResult` idempotence provides an additional guard for later calls.

### No premature close ordering

Close occurs only in `finally` after every relevant read/write:

- optimization and `study.optimize`;
- trial counts and best-trial extraction;
- `merge_parameters`;
- optimized validation;
- threshold analysis;
- `save_study_plots`, which requires active `study`;
- `save_threshold_plots`;
- `study_report`, `best_parameters_report`, `build_comparison_report`;
- `save_optimization_artifacts`;
- `cv_result`, `study_name`, `merge_optimization_metadata`, metadata JSON write;
- `OptimizationResult` construction and logging;
- return-value evaluation.

Focused test instruments `save_study_plots` and asserts close count is zero at that point; final pipeline close count is one. `StudyResult.best_trial` reads `study.best_trial` before close. No active Optuna connection is closed prematurely. Returned `StudyResult.study` should not be reused for further optimization after `run_optimization_pipeline`; the pipeline intentionally closes it before returning. `to_dict`, summary fields, and read-only artifacts are safe outputs.

### Focused tests added

Tests added under `tests/test_optimization/`, total core 299:

- `test_result_close_disposes_session_and_engine_exactly_once`: real Optuna SQLite; wraps `scoped_session.remove` and `engine.dispose`; `close(); close()`; counts exactly one each.
- `test_optimize_exception_closes_storage_exactly_once`: unexpected optimizer exception; close count one; original domain error retained.
- `test_repeated_runs_do_not_accumulate_checked_out_connections`: three real repeated runs; checked-out count `[0,0,0]`.
- `test_pipeline_generates_artifacts_and_updates_metadata` extensions: close count one; `save_study_plots` before close; result `close` after pipeline no-op.
- `test_pipeline_closes_study_when_later_stage_raises`: `_optimized_validation` raises; cleanup once; original exception propagated.
- Existing `test_all_failed_trials_raise_domain_error` verifies no completed trial domain failure.
- Focused run `-W error::ResourceWarning`: **12 passed, 4 unrelated warnings, no ResourceWarning**.
- Full core + coverage + dashboard runs: **no ResourceWarning**.

### Optuna 5.1.0 compatibility and risk

Introspection on pinned Optuna 5.1.0 found:

- `optuna.Study` has no `close`.
- `optuna.storages._cached_storage._CachedStorage` has no `close`.
- `optuna.storages._rdb.storage.RDBStorage` has no `close`.
- `Storage` exposes `remove_session`, but no general public `close` lifecycle.
- `_CachedStorage.remove_session` in pinned 5.1.0 is a no-op.
- `RDBStorage.remove_session` calls `scoped_session.remove()`.
- RDB `engine` is SQLAlchemy; `engine.dispose()` resets/disposes pool.
- Current backend pool observed `QueuePool`, checked-out count zero after cleanup.
- `_CachedStorage`, `RDBStorage`, `_storage`, `_backend`, `scoped_session`, `engine`, and private attributes are version-sensitive.
- No public `close` replacement was available to use. Private internals remain necessary for this pinned version, hence focused tests and `PARTIALLY VERIFIED` compatibility rather than claiming Optuna API guarantee.
- `contextlib.suppress(Exception)` can hide cleanup errors; best-effort cleanup does not prove no hidden external resource leak. No `ResourceWarning` was observed in executed tests. Warning-as-error behavior outside tested scenarios is not claimed.
- Re-run lifecycle tests before upgrading Optuna. A public lifecycle API should replace private introspection if supported.
- `gc_after_trial=True` retained; no `gc.collect()`-based substitute for explicit session/engine cleanup.

## 9. Secret-handling findings

**Static local/Git/wheel findings verified; actual Docker findings blocked; rotation not verified.**

### Files and rules inspected

- `.gitignore`: ignores `.env`, `.env.*`, preserves `!.env.example`, ignores `.streamlit/secrets.toml`, preserves `!.streamlit/secrets.toml.example`, ignores data/model artifacts/caches/build output/logs/temp.
- `.dockerignore`: excludes `.git`, `.streamlit`, `dashboard`, `.env`, `.env.*`, preserves `!.env.example`, excludes `data`, `artifacts`, caches, tests, docs/dev dependencies, model artifacts; model artifacts are runtime read-only mounts.
- `.streamlit/secrets.toml`: local file exists; `SMARTPREDICT_API_KEY` presence and non-template status verified without displaying value; not Git-tracked; not modified; no overwrite; no rotation.
- `.streamlit/secrets.toml.example`: tracked placeholder-only template; `SMARTPREDICT_API_KEY="replace-with-a-unique-ascii-secret"`; no real credential.
- `.env.example`: tracked example, exception to ignore rules; no real secret value recorded.
- `.env`: if present, ignored/untracked and not printed; not created or modified.
- Git tracked list: no actual `.env`, real `secrets.toml`, credentials file, `.streamlit/secrets.toml`, key, token, model secret, raw data, or artifact added by verification.
- `X-API-Key`, `SMARTPREDICT_API_KEY`, `SMARTPREDICT_API_KEY_HEADER`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED`, production env injection names inspected; no value printed.
- Wheel contents: source package + dist-info only; no `.env`, `.streamlit`, `secrets.toml`, `.git`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `data`, `artifacts`, `dashboard`, `.db`, `.sqlite`, `.sqlite3`, `.csv`, `.joblib`, model payload.
- Local key bytes are not contained in tracked files or wheel.
- No secret is included in this report.
- No `docker build`, `docker history`, `docker image inspect`, `docker save`, or image-layer scan occurred; **image-layer claim unavailable**.

### `.gitignore` vs `.dockerignore`

| Path/rule | Git | Docker context |
|---|---|---|
| `.streamlit/secrets.toml` | ignored; untracked | `.streamlit` excluded |
| `.streamlit/secrets.toml.example` | tracked placeholder | `.streamlit` excluded from image |
| `.env` | ignored | excluded |
| `.env.*` | ignored except `.env.example` | excluded except `!.env.example` |
| `.env.example` | tracked placeholder | can enter context |
| `.git` | repository metadata | excluded |
| `data` | ignored | excluded |
| `artifacts` | ignored | excluded; runtime read-only mount |
| `dashboard` | source tracked in Git | excluded from backend image |
| caches/build output | ignored | excluded |
| logs/temp | ignored | excluded |

No credentials were printed, written to reports, committed, added to wheels, or added to temporary E2E repository files. Temporary E2E synthetic key is not a real credential. No `git status` operation displays file contents.

## 10. Warnings, failures, and unresolved issues

### Required final commands

Final **299 + 5**, **32 + 1**, Ruff `0`, Mypy `82 source files`, `compileall`, wheel build, and coverage outputs above were not filtered. No new `noqa`, warning filter, ignore list, or output suppression was added for warnings. `-W error::ResourceWarning` was additive. `contextlib.suppress(Exception)` pre-exists in best-effort Optuna cleanup and is documented; it is not a warning filter.

### Exact retained warnings

Final core run and coverage run, five warnings:

1. `PytestRemovedIn10Warning`: `anyio.pytest_plugin` imports `_pytest.python.CallSpec2`, renamed `CallSpec`; alias removal scheduled for pytest 10; source `anyio/pytest_plugin.py:14`.
2. `StarletteDeprecationWarning`: `fastapi.testclient` uses `httpx` with `starlette.testclient`, deprecated; install `httpx2`; source `fastapi/testclient.py:1`.
3. `ExperimentalWarning`: `optuna.visualization.matplotlib._optimization_history.plot_optimization_history` experimental since v2.2.0; interface may change.
4. `ExperimentalWarning`: `optuna.visualization.matplotlib._param_importances.plot_param_importances` experimental since v2.2.0; interface may change.
5. `UserWarning`: target and region quantiles select same trials; parameter importances equal.

Dashboard run, one warning: same `PytestRemovedIn10Warning` as #1.

Focused Optuna run, four warnings: #1 plus #3, #4, #5. No `ResourceWarning` in any tested final run. No `ResourceWarning` was converted into a silent pass.

### Streamlit warnings

- `use_container_width` deprecation; `Please replace use_container_width with width.`; replacement `width='stretch'` / `width='content'`; removal warning says after 2025-12-31. Existing dashboard usage not changed in this operational phase; no suppression.
- Four page console events in actual E2E (`PAGE_LOG_COUNT=4`); no page error in successful final run.
- Seven server `use_container_width` notices counted in actual temporary Streamlit output; not hidden.
- No complete-success/failure contradiction and no `SchemaValidationError` in final successful E2E.

### Other transient verification findings / failures

- Original `render_batch_distribution` `SchemaValidationError` for `pd.Interval` was reproduced; `astype(str)` fix applied; final browser + dashboard tests pass. No warning suppression.
- Temporary Playwright first attempts exposed Streamlit combobox automation differences and a hidden file input; script interactions corrected. Final real browser run passed. Temporary debug exit and diagnostic prints removed.
- Initial temporary `Start-Process` on Windows required quoting a `.py` path containing spaces; corrected. No repository defect inferred.
- Initial temporary log-scan used `.Contains` on null for empty logs; hardened; final clean scan passed. No secret/customer match.
- `docker compose config --no-interpolate --quiet` known exit 1 `too many colons`; retained. `docker compose config --quiet` exit 0. Runtime blocked.
- Initial local `docker info` output `open //./pipe/dockerDesktopLinuxEngine...`; retained as `BLOCKED`, not hidden.
- `gh`, `actionlint`, Docker daemon, separate Streamlit CI, external pen testing unavailable; not silently skipped in status.
- `git diff --check` CRLF notices retained; no `.gitattributes`/line-ending rewrite performed.
- No test removal, no artifact deletion, no model retraining, no threshold change, no warning suppression.

### `git diff --check`

No whitespace error; CRLF notices on existing modified files are not test failures. No destructive Git operation was run. Existing user changes are preserved. Final verification only changed:

- `src/smartpredict/optimization/study.py`
- `src/smartpredict/optimization/pipeline.py`
- `dashboard/components/charts.py`
- `tests/test_optimization/test_study.py`
- `tests/test_optimization/test_optimization_pipeline.py`
- `.github/workflows/ci.yml` (documentation test step retained/added; no remote claim)
- this required report

`dashboard/components/charts.py` was intentionally restored/fixed with `probability_bin.astype(str)`, not a broad dashboard rewrite. Other `git status` entries remain pre-existing uncommitted work. No claim is made that only this phase created every modified file. Nothing was stashed, reset, cleaned, deleted, committed, or pushed.

## 11. Human actions required

1. **Docker:** start Docker Desktop Linux daemon; verify `docker info` exit 0. Build actual image; start Compose; inspect read-only model artifact mounts; verify env/auth without printing secrets; run `/api/v1/health` with `X-API-Key`; execute authenticated single + batch prediction; verify graceful shutdown; scan image layers/logs for secrets/customer data. Until then statuses remain `BLOCKED` / `NOT VERIFIED`.
2. **Remote CI:** provide `gh` and authorized remote repository access outside this session; dispatch or inspect actual GitHub Actions run for Python 3.13 and every required check; optionally run `actionlint`. Do not treat local YAML parsing as remote CI.
3. **Credentials:** confirm local `SMARTPREDICT_API_KEY` ownership/realness and that it was never shared, committed, logged, or exposed. Rotate it immediately if shared or potentially exposed. Use a distinct high-entropy production key injected by secret manager/environment, not Git/local E2E template. Do not print it. This phase did **not** rotate it.
4. **Production Streamlit, if required:** implement separate service and CI separately; current `NOT IMPLEMENTED`. Containerized Streamlit not claimed.
5. **Optuna upgrades:** pin currently `5.1.0`; rerun lifecycle tests against pinned wheel before any change. Review private `_storage`, `_backend`, `_CachedStorage`, `RDBStorage`, `scoped_session`, `engine`, and cleanup-exception policy. Prefer supported public close if a newer version provides it.
6. **Warnings:** review upstream warnings separately without suppression; no new urgent ResourceWarning identified.
7. **Release review:** perform independent security review/external penetration test, artifact integrity/provenance, backup/restore, capacity, graceful shutdown, and production monitoring outside this verification. No production-ready decision is made here.

## Operational conclusion

SmartPredict passes all six local quality gates, real local FastAPI + Chromium E2E, secret/static artifact checks, and focused pinned-Optuna lifecycle verification. **Docker and remote CI evidence is blocked/not verified; real credential rotation and actual image-layer secret checks require human action; private Optuna internals carry version-compatibility risk; no external penetration test occurred.** Therefore **production readiness is `NOT VERIFIED`, no production-ready claim is made, and this operational verification phase stops here.**
