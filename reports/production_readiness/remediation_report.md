# SmartPredict Remediation Report

**Date:** 2026-12-05  
**Scope:** confirmed safe defects found in comprehensive audit; no locked model/threshold, training, optimization, preprocessing, or prediction-policy changes  
**Preservation:** all pre-existing uncommitted work retained; no `git reset`, `git clean`, destructive checkout, stash, artifact deletion, test removal, warning suppression, or user-file overwrite

## Summary

Implemented focused dashboard correctness/resource fixes and packaging/quality fixes. No Critical known issue remains confirmed in production source; no claim of literally no bugs, full production readiness, Docker success, CI success, external penetration testing, or artifact authenticity is made.

## Fixes implemented

### `REM-001` — duplicate CSV headers

**File:** `dashboard/batch.py`

**Evidence:** pandas silently renames duplicate columns. Duplicate `customerID` could coexist as `customerID` + `customerID.1`, with the second not used as model input.

**Change:** read first raw header row separately, normalize whitespace only for duplicate comparison, reject duplicate normalized names; `utf-8-sig`; explicit 25 MiB upload check; preserve blanks; `on_bad_lines="error"`; `dtype=str`. No source data rewriting.

**Test:** `dashboard/tests/test_dashboard_logic.py::test_csv_duplicate_header_rejected`.

### `REM-002` — duplicate identifiers across atomic chunks

**File:** `dashboard/batch.py`

**Evidence:** backend `validate_dataset` checks `DUPLICATE_ID` only within each `POST /predict/batch`. `max_batch_records` chunking could split duplicate IDs across requests.

**Change:** `process_batch` collects `record.get(identifier, "").strip()` for all records before `make_chunks`, rejects duplicate values, returns explicit `duplicate_identifier`, no prediction called, no output for failed rows. `csv_validation` also checks duplicate IDs. Original identifiers/order otherwise unchanged.

**Tests:** `test_csv_duplicate_identifiers_rejected_across_chunks`, `test_csv_duplicate_identifiers_rejected...` CSV validation, existing row-alignment/chunk tests.

### `REM-003` — HTTPX resource cleanup

**File:** `dashboard/app.py`

**Change:** `@st.cache_resource(... on_release=lambda client: client.close())`; no change to `SmartPredictApiClient.close`; no cached secrets/predictions.

**Tests/quality:** `SmartPredictApiClient` `with`/`close` tests, Mypy, AppTest. No claim OS-level shutdown observed under Docker.

### `REM-004` — build-context secret exclusion

**File:** `.dockerignore`

**Evidence:** `.env`, `.streamlit`, local `secrets.toml`, dashboard are not needed in API image; `Dockerfile` only copies `configs`, source, requirements, wheel. Actual key not printed.

**Change:** `.streamlit`, `dashboard` excluded. `.gitignore` already ignores `.streamlit/secrets.toml`; `.env`, `.env.*`, `data`, `artifacts`; no real secret added.

**Tests:** source inspection, `git check-ignore`, `git ls-files`, wheel inspection. Docker **NOT VERIFIED**.

### `REM-005` — Optuna SQLite cleanup

**Files:** `src/smartpredict/optimization/study.py`, `src/smartpredict/optimization/pipeline.py`, `tests/test_optimization/test_study.py`

**Evidence:** `ResourceWarning`s for unclosed `sqlite3.Connection` in baseline coverage run. `gc_after_trial` alone isn’t explicit engine disposal. Known `ExperimentalWarning` and `UserWarning` remain and are not hidden.

**Change:** `close_optuna_storage` calls `remove_session()` then `engine.dispose()` on Optuna `_storage`, `_storage._backend`, and any wrapped `engine`; `contextlib.suppress(Exception)` only around cleanup to avoid masking results; `StudyResult.close()`; `run_optimization_workflow` closes after artifacts; tests close. No `pytest` warning filter.

**Tests:** `tests/test_optimization/test_study.py`, `test_optimization_pipeline.py`, full suite; no Optuna SQLite `ResourceWarning`.

### `REM-006` — dashboard static checks and separate requirements

**Files:** `pyproject.toml`, `.github/workflows/ci.yml`, `dashboard/requirements.txt`

**Evidence:** Ruff `src=["src","tests"]`, Mypy only `smartpredict`, CI no dashboard test/compile, missing `streamlit` stubs, `pytest<9` conflicts with `pytest==9.2.0`.

**Change:** Ruff includes `dashboard`; Mypy checks `dashboard` + `smartpredict`, `streamlit.*` ignored; CI installs dashboard requirements, caches its path, compiles `src tests dashboard`, runs `dashboard/tests`; separate `pytest>=8`; no core dependency added.

**Tests:** `ruff check .`, `mypy`, `compileall`, 32 dashboard tests. GitHub CI itself **NOT VERIFIED**.

### `REM-007` — README Ruff command

**File:** `README.md`

**Change:** `python -m ruff check src tests` → `python -m ruff check .`; `compileall` includes dashboard.

**Tests:** `tests/test_documentation.py`, Ruff.

### `REM-008` — dependency conflict

**File:** `dashboard/requirements.txt`

**Change:** `pytest<9.0` → `pytest>=8.0`. `httpx`, `pandas`, `streamlit` ranges remain compatible with pinned core.

**Tests:** manifest inspection + fresh core `pip check`. No claim full `pip-audit` was run.

### `REM-009` — unnecessary dashboard construction

**File:** `dashboard/batch.py`

**Change:** removed redundant `records`/`_` in `csv_validation`; duplicate-ID logic uses explicit list.

**Tests:** Ruff + dashboard tests.

### `REM-010` — public metadata/path handling (verification, no weakening)

**Files:** no source change; verified `src/smartpredict/api/routes/endpoints.py`, `src/smartpredict/api/errors.py`, `dashboard/formatting.py`

**Evidence:** internal artifact `raw_path`, local `local_plot`, optimization storage paths can exist in artifacts; public `/model/info` has allowlist + `_sanitize_metadata`, `/schema` has no paths, `/limits` safe, `PredictionResponse` no server paths, dashboard safe metadata. No public SHAP/report artifact route.

**Tests:** `test_model_info_hides_internal_paths`, `test_schema_does_not_expose...`, `test_safe_metadata_redaction`, `test_unexpected_non_json_error_is_safe`, `test_secret_redaction`, wheel inspection.

### `REM-011` — `ExplainabilityError` mapping (documented, no unrelated SHAP change)

**Files:** no change.

**Evidence:** `app.py` registers `ExplainabilityError` → `bad_request` (400); `errors.ERROR_CODES` has `explanation_failed`. Current app has no FastAPI SHAP route. User scope forbids new SHAP API. No silent change.

**Residual:** if SHAP HTTP endpoint is added, server failure should map to 503/500 rather than generic 400, with regression test. No current endpoint affected.

### `REM-012` — `.streamlit/secrets.toml` (no secret exposure)

**Files:** `.gitignore`, `.dockerignore`, `.streamlit/secrets.toml.example`, no modification of `.streamlit/secrets.toml`.

**Evidence:** local `.streamlit/secrets.toml` exists in working tree/uploaded archive; untracked + ignored; contains `SMARTPREDICT_API_KEY`; non-empty and not template; value not printed; not in wheel/Docker context. `.streamlit/secrets.toml.example` is harmless placeholder. No Git tracking or build inclusion found.

**Action requiring human decision:** if it contains a real credential and the archive was shared, rotate it out-of-band and audit recipients. Do not “fix” by printing or committing it. No `git` removal of local file performed.

## Exact changed/new files in this audit

### Modified

- `.dockerignore`
- `.github/workflows/ci.yml`
- `.gitignore`
- `README.md`
- `dashboard/app.py`
- `dashboard/batch.py`
- `dashboard/requirements.txt`
- `pyproject.toml`
- `src/smartpredict/optimization/pipeline.py`
- `src/smartpredict/optimization/study.py`
- `tests/test_optimization/test_study.py`

### Modified in this audit plus retained existing phase changes

The working tree already contains many uncommitted Phase 1/2 changes. This audit does not claim those were introduced here and does not reset them. Prior phase modifications to `dashboard`, API, tests, docs, `.streamlit`, `.env.example`, `Dockerfile`, `docker-compose.yml`, `requirements*.txt`, `configs`, `scripts`, `src`, `tests`, `.github`, `reports`, and `artifacts` remain as found.

### New production-readiness deliverables

- `reports/production_readiness/comprehensive_audit.md`
- `reports/production_readiness/remediation_report.md`
- `reports/production_readiness/ml_evaluation_review.md`
- `reports/production_readiness/streamlit_integration_audit.md` (retained)
- `reports/production_readiness/baseline_report.md` (retained)
- `reports/production_readiness/progress_report.md` (appended)
- `reports/production_readiness/security_review.md` (appended)

### New regression tests in this audit

- `dashboard/tests/test_dashboard_logic.py::test_csv_duplicate_header_rejected`
- `dashboard/tests/test_dashboard_logic.py::test_csv_duplicate_identifiers_rejected_across_chunks`
- Existing `tests/test_optimization/test_study.py` updated to close Optuna storage; no test removed or weakened.

### No unrelated artifacts changed

No `best_model.joblib`, `preprocessing_pipeline.joblib`, `model_metadata.json`, `model_comparison.json`, `final_test_report.json`, `final_test_report.previous.json`, `data/raw`, `data/processed`, Optuna database, local `.streamlit/secrets.toml`, `.env`, or user-created file was modified by this audit. Build/test caches are not user artifacts and are not deliverables. No generated temporary scripts are in the repository.

## Exact verification commands and results

```powershell
python -B -m pytest -q
# 295 passed, 5 warnings

python -B -m pytest dashboard/tests -q
# 32 passed, 1 warning

python -B -m pytest tests/test_documentation.py dashboard/tests -q
# documentation + dashboard subset

python -B -m pytest -q --cov=smartpredict --cov-report=term-missing
# full coverage measured; exact TOTAL in progress_report.md

python -B -m ruff check --no-cache .
# All checks passed!

python -B -m mypy --config-file pyproject.toml
# Success: no issues found in 82 source files

python -B -m compileall -q src tests dashboard
# exit 0

python -B -m compileall -q src tests
# relevant core command also passes
```

CLI help (`prepare_data`, `train`, `optimize`, `explain`, `serve`, `healthcheck`) exit 0 in source and fresh isolated environment. `python -m streamlit --version` = `Streamlit, version 1.68.0`. Streamlit `AppTest.from_file("dashboard/app.py").run()` has `app_test_exception_count=0`; non-suppressed bare-mode warning may appear. Actual local FastAPI + `SmartPredictApiClient` test returned health 200, schema 21 fields/19 model inputs, single n=1, batch n=2, `X-API-Key`, unauthenticated 401; actual `smartpredict.deployment.healthcheck` returned `healthcheck_exit=0`. No live secrets printed.

Packaging:

```text
python -m build --wheel --no-isolation
Successfully built smartpredict-0.1.0-py3-none-any.whl
fresh python -m venv (no --system-site-packages)
pip install <wheel>
pip check: No broken requirements found
fresh_import_ok 0.1.0
app_factory_ok True
CLI help exit 0
```

No Docker command success is claimed; `docker info` cannot connect. No external CI run. No `pip-audit`, OSV, or penetration test is claimed.

## Remaining work not safely fixed in this pass

1. **`REM-011`** optional `ExplainabilityError` HTTP mapping only becomes relevant if SHAP API is added (forbidden now).
2. **`.streamlit/secrets.toml` rotation** requires human ownership/confirmation; no real value printed.
3. **No artifact signature.** Requires external trust root/signed release; no safe local fix.
4. **No application rate limiting/TLS.** Requires gateway/proxy/policy; no safe code-only claim.
5. **No full concurrency/memory bound.** Body limits don’t bound aggregate concurrent memory; use resource limits.
6. **No fresh untouched data for future evaluation.** Existing test was inspected in reports; not altered. New model claims require a new sealed dataset.
7. **No statistical significance established for XGBoost.** Paired bootstrap CI includes zero; no metric switch or retuning.
8. **No probability calibration acceptance.** No calibrator; no claim calibrated probabilities.
9. **No `PROJECT_ROOT` auto-discovery in arbitrary installed layout.** Set explicit `SMARTPREDICT_CONFIGS_DIR`, `SMARTPREDICT_ARTIFACTS_DIR`, `SMARTPREDICT_MODELS_DIR`, `SMARTPREDICT_REPORTS_DIR`.
10. **No Docker/CI/deployment verification.** `NOT VERIFIED`.
11. **No external security verification.** `NOT VERIFIED`.
12. **Known library warnings remain.** `anyio`, Starlette, Optuna experimental/user warnings; no suppression. `pip` shared-env unrelated conflicts remain; isolated core check passes.
