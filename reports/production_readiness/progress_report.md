# SmartPredict Production Readiness — Progress Report

**Date:** 2026-12-04  
**Repository:** `C:\Users\BARTARCCC\Desktop\Customer Churn Prediction`  
**Working tree:** Uncommitted remediation work preserved  
**Report status:** Phase 0–2 accepted; all Phase 2 findings resolved in the working tree; Docker runtime remains **NOT VERIFIED**

This report records the actual repository state at the start of the resumed remediation work. No previous changes were reset, stashed, checked out, or discarded. The only production-readiness report present at the start of this audit was `reports/production_readiness/baseline_report.md`; this file is new.

---

## 1. Audit of current repository state

### 1.1 Git state

`git status --short` shows 32 modified tracked files and 13 untracked source/test/report files.

Modified tracked files:

```text
.env.example
Dockerfile
configs/train.yaml
docker-compose.yml
scripts/inference_smoke.py
src/smartpredict/api/app.py
src/smartpredict/api/dependencies.py
src/smartpredict/api/routes/endpoints.py
src/smartpredict/cli/train.py
src/smartpredict/config/loader.py
src/smartpredict/config/schema.py
src/smartpredict/config/settings.py
src/smartpredict/evaluation/metrics.py
src/smartpredict/evaluation/service.py
src/smartpredict/explainability/service.py
src/smartpredict/models/artifacts.py
src/smartpredict/models/metadata.py
src/smartpredict/models/pipeline.py
src/smartpredict/optimization/pipeline.py
src/smartpredict/optimization/study.py
src/smartpredict/optimization/threshold.py
tests/test_api/test_api.py
tests/test_cli_train.py
tests/test_config.py
tests/test_config_loader.py
tests/test_deployment/conftest.py
tests/test_deployment/test_deployment.py
tests/test_evaluation/test_metrics.py
tests/test_models/test_training_pipeline.py
tests/test_optimization/test_optimization_pipeline.py
tests/test_optimization/test_study.py
tests/test_optimization/test_threshold.py
```

Untracked files:

```text
reports/
scripts/refresh_final_report.py
src/smartpredict/api/errors.py
src/smartpredict/api/middleware.py
src/smartpredict/evaluation/final_report.py
src/smartpredict/models/contract.py
src/smartpredict/models/loader.py
tests/test_api/test_api_security.py
tests/test_api/test_request_guards.py
tests/test_deployment/test_artifact_boundary.py
tests/test_deployment/test_contract_loader.py
tests/test_deployment/test_deployment_configuration.py
tests/test_deployment/test_final_report.py
tests/test_models/test_contract.py
```

`git diff --stat` for tracked files reports 32 files changed, 1078 insertions, and 288 deletions. Git emits LF/CRLF warnings; no line-ending conversion was performed.

### 1.2 Existing code and test review

Reviewed during this audit:

- `src/smartpredict/api/middleware.py`
- `src/smartpredict/api/app.py`
- `src/smartpredict/api/errors.py`
- `src/smartpredict/api/dependencies.py`
- `src/smartpredict/config/settings.py`
- `src/smartpredict/models/contract.py`
- `src/smartpredict/models/loader.py`
- `src/smartpredict/models/inference.py`
- `tests/test_api/test_api_security.py`
- `tests/test_api/test_request_guards.py`
- `tests/test_deployment/`
- `reports/production_readiness/baseline_report.md`

The middleware registration, FastAPI exception handlers, Starlette request parsing, and FastAPI body-limit implementation were inspected while resolving H2.

### 1.3 Temporary investigation files

Two temporary probes exist outside the production source tree:

```text
C:\Users\BARTARCCC\AppData\Local\Temp\opencode\probe_middleware.py
C:\Users\BARTARCCC\AppData\Local\Temp\opencode\probe_fastapi_size.py
```

They are investigation aids only and must be removed after H2 is verified.

---

## 2. Completed findings with evidence

### C1 — Docker Python runtime mismatch

**Status:** Implemented, pending final deployment verification.

Evidence from the existing work:

- `Dockerfile` now pins `mcr.microsoft.com/devcontainers/python@sha256:b4fbd7b45558b3b62ef2d19dd218261a14a11b4d1c5c2cd67236ecf3c8b3556d`.
- The image config was queried and reports `PYTHON_VERSION=3.13.18`.
- `ARG PYTHON_MAJOR_MINOR=3.13` was added and the saved artifact contract records Python major/minor `3.13`.
- All `requirements-runtime.txt` pins were checked against CPython 3.13 Linux wheel availability.
- `tests/test_deployment/test_deployment_configuration.py` contains static contract tests for the image tag and artifact Python major/minor.
- Docker build/start remains **NOT VERIFIED** because the Docker daemon is unavailable.

### C2 — Missing report artifacts in Docker deployment

**Status:** Implemented, pending final deployment verification.

Evidence from the existing work:

- `docker-compose.yml` mounts both `./artifacts/models` and `./artifacts/reports` read-only.
- `SMARTPREDICT_REPORTS_DIR=/app/artifacts/reports` is set in `Dockerfile` and Compose.
- `.env.example` documents both host-side directories.
- `docker compose config` previously validated both mounts with `read_only: true`.
- Actual container startup and prediction requests remain **NOT VERIFIED** because the Docker daemon is unavailable.

### H1 — API authentication disabled by default

**Status:** Implemented, pending final H2 and full-suite acceptance.

Evidence from the existing work:

- `Settings` now requires `SMARTPREDICT_API_KEY` in production and rejects `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true` in production.
- Development can explicitly opt out with `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true`.
- API keys must be ASCII and are compared with `hmac.compare_digest`.
- `docker-compose.yml` requires `SMARTPREDICT_API_KEY` and sets `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`.
- Authentication tests exist in `tests/test_api/test_api_security.py`.

### H3 — Inconsistent artifact deserialization trust boundary

**Status:** Implemented, pending full-suite acceptance.

Evidence from the existing work:

- Central loader added at `src/smartpredict/models/loader.py`.
- API, explainability, optimization, and inference smoke paths now delegate to `load_validated_bundle`.
- Direct `joblib.load` calls were removed from those entry points.
- Regression tests exist in `tests/test_deployment/test_artifact_boundary.py`.
- Checksum authenticity remains self-reported drift detection, not tamper-proof provenance; this must be documented in the security review.

### Phase 1 verification already recorded

- Targeted Phase 1 tests: `26 passed`.
- Full suite at that point: `226 passed, 5 warnings`.
- Mypy: `Success: no issues found in 58 source files`.
- Docker Compose static configuration validated.
- Docker daemon unavailable, so runtime deployment remains **NOT VERIFIED**.

---

## 3. Completed finding: H2 — request body-size enforcement bypass

**Status:** **FIXED.**

Root cause:

- FastAPI 0.165 wraps arbitrary exceptions raised while parsing a request body into `HTTPException(status_code=400, detail="There was an error parsing the body")`.
- The previous middleware raised a plain `Exception` from `receive`, so missing, false, or chunked oversized bodies reached the client as 400 instead of 413.
- A declared `Content-Length` above the limit already returned 413 because it was rejected before parsing; streamed bodies did not.

Implementation:

- `RequestTooLarge` now subclasses `HTTPException` with status 413 and the same canonical detail payload used by the middleware.
- `RequestGuardsMiddleware` still counts every actual `http.request` body chunk, so `Content-Length` is never trusted for the actual byte budget.
- Declared, missing, invalid, false, chunked, exact-limit, and one-byte-over cases are all exercised through the real FastAPI application with a stubbed prediction endpoint that records invocations.
- Oversized single and batch requests assert that the prediction endpoint is never invoked, proving rejection happens before JSON model work.
- Temporary ASGI/FastAPI probes were removed after the investigation.

Tests added or updated in `tests/test_api/test_request_guards.py`:

1. Normal JSON prediction request.
2. Oversized request with `Content-Length`.
3. Oversized request without `Content-Length`.
4. Chunked oversized request.
5. Incorrect (understated) `Content-Length`.
6. Request exactly at the size limit.
7. Request one byte above the size limit.
8. Valid batch prediction.
9. Oversized batch prediction.
10. Consistent 413 response for declared and streamed bodies.

Fresh evidence:

```text
python -B -m pytest -q -p no:cacheprovider tests/test_api/test_request_guards.py tests/test_api/test_api_security.py
25 passed, 2 warnings in 0.97s

python -B -m pytest -q -p no:cacheprovider
252 passed, 5 warnings in 19.91s

python -B -m ruff check --no-cache .
All checks passed!

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 60 source files
```

The full suite was green after updating the explainability fixture to write a complete, checksummed artifact bundle (`comparison` and `final_test` included) instead of weakening the central loader.

---

## 4. Remaining findings under review

> **Phase 2 update (2026-12-04):** every finding below was addressed in the
> Phase 2 pass. Section 10 records the root cause, change, tests, and execution
> evidence for each item. The list is retained as the historical audit snapshot.

The following audit findings have not yet been accepted in this resumed pass:

- H4 — threshold propagation can reset to 0.5.
- H5 — stale and contradictory README.
- H6 — custom `configs_dir` ignored during artifact loading.
- H7 — inconsistent API error response schemas.
- H8 — Ruff failures and missing CI workflow.
- M1 — stale threshold analysis schema.
- M2 — inconsistent final-report schemas.
- M3 — hardcoded health endpoint.
- M4 — duplicated batch-size limits.
- M5 — artifact I/O errors incorrectly mapped.
- M6 — checksums do not establish authenticity.
- M7 — validation rule keys not schema-checked.
- M8 — invalid processed data can enter optimization.
- M9 — preprocessor silently skips missing features.
- M10 — inert and duplicated configuration fields.
- M11 — import-cycle workarounds and legacy architecture.
- M12 — dependency manifest inconsistency.
- M13 — excessive metadata exposure through `/model/info`.
- M14 — missing deployment and integration tests.
- L1 — non-ASCII API keys. Implemented but not yet fully accepted in the final pass.
- L2 — prediction runtime errors incorrectly classified.
- L3 — case-sensitive checksum comparison.
- L4 — unrestricted health-check URL schemes.
- L5 — import-time application initialization.
- L6 — minor documentation/configuration hygiene.

Some of these may already have partial implementations in the working tree. They still require source review, regression tests, and execution evidence.

---

## 5. Tests already executed

### Resumed audit and H2 acceptance

```text
python -B -m pytest -q -p no:cacheprovider tests/test_api/test_request_guards.py tests/test_api/test_api_security.py
25 passed, 2 warnings in 0.97s

python -B -m pytest -q -p no:cacheprovider tests/test_explainability
4 passed, 1 warning in 1.36s

python -B -m pytest -q -p no:cacheprovider
252 passed, 5 warnings in 19.91s

python -B -m ruff check --no-cache .
All checks passed!

python -B -m mypy --cache-dir=<temp> --config-file pyproject.toml
Success: no issues found in 60 source files
```

### Earlier Phase 1 verification

```text
Targeted Phase 1 tests: 26 passed
Full suite: 226 passed, 5 warnings
Mypy: Success: no issues found in 58 source files
docker compose config: validated models and reports mounts as read-only
```

The two earlier full-tree Ruff `E501` failures were corrected by wrapping the affected signature/assertion; no lint rule was disabled.

---

## 6. Tests not yet executed in this resumed pass

- Coverage measurement.
- Package build/install.
- Python byte-compilation/import checks (to be rerun in final verification).
- Docker image build.
- Docker Compose startup.
- Real in-container prediction and batch prediction.
- Authentication and health checks against a running container.

---

## 7. Current blockers and risks

1. **Docker daemon unavailable.** The Docker engine pipe is not reachable, so build/start/health/prediction-in-container checks cannot be truthfully claimed. They must remain **NOT VERIFIED** unless Docker becomes available.
2. **Coverage tools unavailable.** `pytest-cov` and `coverage` were previously reported as not importable despite being declared. Coverage must not be claimed until measured.
3. **Uncommitted working tree.** All changes remain uncommitted and must be preserved.
4. **No fabricated validation.** No deployment success, coverage, or model metrics are claimed without execution evidence.

---

## 8. Next action

Proceed sequentially through C1, C2, H1, H3 verification and then H4–H8, M1–M14, and L1–L6, recording root cause, fix, tests, and evidence for each finding.

---

## 9. M8, M9, and M14 focused pass (2026-12-04)

The original Phase 0 baseline report records blockers (DEP-1 etc.) but does not contain the later M8/M9/M14 finding IDs; those labels come from the resumed audit's finding list. The exact audit wording available in this working tree is: M8 "invalid processed data can enter optimization", M9 "preprocessor silently skips missing features", and M14 "missing deployment and integration tests".

### M8 — invalid processed data can enter optimization

- **Status before this pass:** ALREADY FIXED IN MAIN PATH, with a public-contract mismatch. `run_optimization_pipeline()` already called `_validated_frame()` on both train and validation frames before `_baseline_validation()`, `cross_validate_params()`, `create_or_load_study()`, `run_optimization()`, or any injected `model_factory` call. `load_optimization_inputs()` is only an input loader; its frames are validated by the sole caller (`run_optimization_pipeline()` and `run_optimization_workflow()`). No CLI path calls study/trial/model APIs directly.
- **Root cause of remaining mismatch:** `_validated_frame()` raised `DataValidationError`, while `run_optimization_pipeline()` documents and consistently raises `OptimizationError`.
- **Changes made:** translated `DataValidationError` from split validation into `OptimizationError` at `_validated_frame()` without changing validation rules or relaxing any check.
- **Files changed:** `src/smartpredict/optimization/pipeline.py`, `tests/test_optimization/test_optimization_pipeline.py`.
- **Tests added:** `test_invalid_optimization_data_is_rejected_before_optimization_starts` injects an invalid target label and spies on the model factory, `cross_validate_params`, and `create_or_load_study`; it asserts the `OptimizationError` and that none of those optimization entrypoints were called.
- **Test commands and actual results:**

  ```text
  python -B -m pytest -q -p no:cacheprovider tests/test_optimization/test_optimization_pipeline.py
  3 passed, 4 warnings in 4.02s
  ```

- **Final status:** FIXED (source alignment plus rejecting regression test).

### M9 — preprocessor silently skips missing features

- **Status before this pass:** partially fixed in source. `prepare_features_frame()` had already been changed to raise `FeatureEngineeringError` when declared numeric/categorical columns are absent.
- **Root cause:** earlier versions skipped missing declared columns with `continue`, allowing inference/training to proceed with incomplete features.
- **Changes made:** no further source change; added regression coverage for missing numeric column, missing categorical column, extra undeclared column, and valid dtype handling.
- **Files changed:** `tests/test_features/test_preprocessor.py`.
- **Tests added:** `test_prepare_features_frame_rejects_missing_declared_column`, `test_prepare_features_frame_rejects_missing_categorical_column`, `test_prepare_features_frame_allows_extra_columns_and_valid_input`.
- **Test commands and actual results:**

  ```text
  python -B -m pytest -q -p no:cacheprovider tests/test_features/test_preprocessor.py
  11 passed, 1 warning in 0.62s
  ```

- **Final status:** FIXED (source fix existed; now independently verified).

### M14 — missing deployment and integration tests

- **Status before this pass:** PARTIALLY FIXED. Existing `tests/test_deployment` covered bundle loading, health/prediction endpoints, error paths, failed deserialization guards, Python/contract compatibility, Dockerfile Python 3.13 pin, Compose models/reports read-only mounts, and final-report refresh. Fixtures in `tests/test_deployment/conftest.py` constructed bundles with `DummyClassifier` and explicit metadata rather than exercising real training output. No test covered `.dockerignore` exclusions, Dockerfile runtime entrypoints/healthcheck, or a real training-produced bundle being loaded and served.
- **Gaps compared with audit note:** training -> save -> serve integration, `.dockerignore` hygiene, and container entrypoint/healthcheck configuration. CLI train/serve modules already had separate parser/help tests.
- **Changes made:** added static deployment-config assertions and a synthetic end-to-end integration test that runs `run_training_workflow()`, creates the API with the trained artifact directories, verifies health readiness, and posts a real raw validation record for prediction.
- **Files changed:** `tests/test_deployment/test_deployment_configuration.py`, `tests/test_deployment/test_training_serving_integration.py` (new).
- **Tests added:** `test_dockerignore_keeps_runtime_secrets_and_dev_artifacts_out_of_context`, `test_dockerfile_uses_declared_runtime_entrypoints_and_healthcheck`, `test_trained_bundle_can_be_served_through_api`.
- **Risk coverage:** `.dockerignore` test prevents secrets/data/dev files from entering the image context; Dockerfile entrypoint test protects the supported CLI module paths and health probe; integration test proves saved training artifacts satisfy the production loader and can serve predictions.
- **Test commands and actual results:**

  ```text
  python -B -m pytest -q -p no:cacheprovider tests/test_deployment/test_deployment_configuration.py
  9 passed, 1 warning in 0.75s

  python -B -m pytest -q -p no:cacheprovider tests/test_deployment/test_training_serving_integration.py
  1 passed, 2 warnings in 1.50s
  ```

- **Final status:** FIXED for auditable local static/integration coverage. Docker image build, Compose startup, and in-container prediction remain NOT VERIFIED because the Docker daemon is unavailable; no new claim is made about them.

### Focused-pass aggregate verification

```text
python -B -m ruff check --no-cache .
All checks passed!

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 61 source files

python -B -m pytest -q -p no:cacheprovider
265 passed, 5 warnings in 31.51s
```

---

## 10. Phase 2 remediation pass (2026-12-04)

This section records the Phase 2 work that closes the remaining accepted
findings. Every change was made on top of the existing uncommitted working tree;
no reset, stash, checkout, or destructive Git operation was performed. Each task
was verified with targeted tests before the full-suite, Ruff, and Mypy gates.

### H1 — API authentication disabled by default

- **Root cause:** `Settings.allow_unauthenticated` defaulted to `True`, so an
  unconfigured service silently served unauthenticated requests.
- **Change:** default changed to `False` in `src/smartpredict/config/settings.py`.
  Production validation still rejects a missing key and still rejects the
  unauthenticated opt-in outright.
- **Documentation:** `.env.example` now sets
  `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`; the README authentication section
  states that authentication is required by default and that unauthenticated
  access is an explicit development/testing opt-in.
- **Tests/fixtures:** the shared `settings` fixture and the deployment fixtures
  now opt in explicitly, so contract tests remain focused. New regressions
  `test_default_settings_require_authentication` and
  `test_production_rejects_unauthenticated_opt_in` assert the secure default and
  the production rejection.
- **Targeted result:** `tests/test_api/test_api_security.py` plus
  `tests/test_config.py` → `28 passed`.
- **Status:** FIXED.

### H5 / DOC-1 — stale and contradictory README

- The Docker roadmap entry changed from “Done” to “Implemented; the current
  Python 3.13 image build and container run are **NOT VERIFIED** in this
  environment.”
- In the README, the broken `final_production_readiness_report.md` reference was
  replaced with the existing
  `reports/production_readiness/progress_report.md`.
- The runtime configuration table now advertises
  `SMARTPREDICT_ALLOW_UNAUTHENTICATED` default `false`.
- `tests/test_documentation.py` was added to enforce three static invariants:
  every referenced report document exists, every relative Markdown link
  resolves, and `.env.example` plus the README table advertise the secure
  authentication default.
- **Status:** FIXED.

### M1 — stale threshold analysis schema

- **Investigation:** the on-disk report is schema `1.0`, but the generated
  payload had grown additive evidence fields: `business_costs`,
  `baseline_vs_selected`, `eligible_thresholds`, `fallback_used`,
  per-threshold `false_positives`/`false_negatives`/`expected_cost_per_record`/
  `selection_score`/`eligible`. Leaving the version at `1.0` misrepresented that
  contract.
- **Change:** `THRESHOLD_REPORT_SCHEMA_VERSION` bumped to `1.1` and a
  `SUPPORTED_THRESHOLD_REPORT_SCHEMA_VERSIONS = {"1.0", "1.1"}` constant added in
  `src/smartpredict/optimization/threshold.py`. `merge_optimization_metadata`
  continues to preserve the version recorded in an older report.
- **Tests:** an exact-schema/required-field test for `1.1`, plus a legacy `1.0`
  metadata-merge test that omits the newer fields. Targeted result:
  `12 passed`.
- **Note:** the committed/on-disk `artifacts/optimization/threshold_analysis.json`
  remains legacy `1.0`. It was neither fabricated nor overwritten; the loader
  path accepts it.
- **Status:** FIXED.

### M3 — hardcoded health endpoint

- **Change:** added behavioral regressions that build a degraded artifact object
  and call the real `/health` route.
- **Tests:** `test_health_reports_degraded_when_model_is_missing` and
  `test_health_reports_degraded_when_preprocessor_is_missing` assert HTTP 200,
  `status="degraded"`, `artifacts_ready=False`, and the exact loaded flags.
- **Status:** VERIFIED.

### M5 — artifact I/O errors incorrectly mapped

- **Change:** the existing loader already normalized unreadable components; this
  pass added the missing regression. The test denies `Path.open` for a
  checksummed component and asserts a domain `ArtifactError` with the component
  label, plus the `PermissionError` cause.
- **Status:** VERIFIED.

### L3 — case-sensitive checksum comparison

- **Change:** regression test rewrites every recorded digest to uppercase and
  confirms `verify_bundle_integrity` still accepts the bundle. The implementation
  already compared with `.lower()`.
- **Status:** VERIFIED.

### M7 — validation rule keys not schema-checked

- **Scope clarification:** the finding concerns validation-rule keys, not
  arbitrary top-level YAML keys. `DatasetSpec.__post_init__` already rejects
  range rules for non-numeric columns and category rules for undeclared columns.
- **Tests added:** numeric-range for a non-numeric column, category rule for an
  undeclared column, and a valid `SeniorCitizen` integer range/category case.
- **Status:** VERIFIED (source behavior already present; coverage added).

### L4 — unrestricted health-check URL schemes

- **Change:** parametrized regression over `ftp`, `file`, hostless `http`/
  `https`, bare hostnames, and empty strings. The test monkeypatches `urlopen`
  with a guard that fails if the network layer is reached, proving invalid URLs
  are rejected before any request.
- **Status:** VERIFIED.

### L5 — import-time application initialization

- **Change:** strengthened `test_application_imports` to assert that importing
  `smartpredict.api.app` and `smartpredict.api` creates no `FastAPI` instance and
  exposes no module-level `app` object.
- **Status:** VERIFIED.

### L6 — optional documentation/configuration hygiene

- Delivered as `tests/test_documentation.py` (report references, local Markdown
  links, secure documented default). See also H5/DOC-1.
- **Status:** FIXED.

### M6 — checksums do not establish authenticity

- Created `reports/production_readiness/security_review.md`.
- It documents the actual controls (hashed shared-secret comparison with
  `hmac.compare_digest`, secure default, production guard, request-size and
  batch limits, sanitized errors, artifact drift detection) and their residual
  risks (no TLS termination, no per-client identity/rotation, no rate limiting).
- It explicitly distinguishes **integrity** (SHA-256 drift detection over four
  bundle files) from **authenticity** (no signature, MAC, or provenance; a
  rewritten file plus rewritten metadata can stay mutually consistent).
- **Status:** DOCUMENTED.

### M12 / DEP-1 — dependency manifest consistency

- Manifest roles are now asserted by
  `test_dependency_manifests_are_consistent`:
  - `pyproject.toml` runtime dependencies match `requirements.txt` package names;
  - `pyproject.toml` dev extras match `requirements-dev.txt`, which includes
    `-r requirements.txt`;
  - `requirements-runtime.txt` is a reduced CPU-only serving set that contains
    the declared serving packages, excludes training/explainability/dev tooling
    and NVIDIA CUDA packages, and agrees with the full pins on overlapping
    versions.
- The reduced runtime set is intentionally preserved; manifests were not merged.
- **Targeted result:** `10 passed`.
- **Status:** FIXED.

### Discovered during build verification — `smartpredict.cli.optimize` import cycle

- **Symptom:** `python -m smartpredict.cli.optimize --help` failed with
  `ImportError: cannot import name 'evaluate_model' from partially initialized
  module 'smartpredict.evaluation.service'`. All other CLI modules worked.
- **Chain:** `optimization.artifacts` → `evaluation.metrics` (loads
  `evaluation/__init__`) → `evaluation.service` → `models.prediction` (loads
  `models/__init__`) → `models.pipeline` → `evaluation.service` (still
  initializing).
- **Fix:** `evaluation/service.py` now imports `binary_targets` and
  `generate_predictions` lazily inside `evaluate_model`, with a comment naming
  the cycle. Runtime behavior is unchanged.
- **Regression:** `tests/test_cli_optimize.py` runs the command in a fresh
  interpreter (the failure only appears when this module is imported first).
- **Exit status after fix:** local source and installed wheel both return `0` for
  `prepare_data`, `train`, `optimize`, `explain`, `serve`, and `healthcheck`
  `--help`.
- **Status:** FIXED.

### Package build, install, and import verification

```text
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir <temp>
BUILD_EXIT=0
smartpredict-0.1.0-py3-none-any.whl   133290 bytes   (65 files)

python -m pip install --no-deps --force-reinstall <wheel>   (isolated venv)
INSTALL_EXIT=0
import smartpredict                -> <venv>/Lib/site-packages/smartpredict/__init__.py
version                            -> 0.1.0
smartpredict.api.create_app        -> callable
Settings default auth              -> False
explicit opt-in auth               -> True
```

The venv used `--system-site-packages` because the full third-party runtime was
already installed globally; the wheel itself resolved first and all imports came
from the venv. This is an install/import check, not a from-scratch dependency
resolution test.

### Final Phase 2 gating results

```text
python -m pytest -q --cov=smartpredict --cov-report=term-missing
286 passed, 17 warnings in 37.09s
TOTAL   3913 statements   602 missed   788 branches   186 partial   83%

python -B -m ruff check --no-cache .
All checks passed!   (exit 0)

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 61 source files   (exit 0)

python -B -m compileall -q src tests
(exit 0)
```

The 17 warnings are third-party and were not suppressed: one `anyio`
`PytestRemovedIn10Warning`, one Starlette/httpx `TestClient` deprecation, and
fifteen SQLAlchemy/Optuna unclosed-SQLite `ResourceWarning`s. Coverage is
reported as measured; no tests were added to inflate it.

### Residual limitations (unchanged)

- **Docker remains NOT VERIFIED.** The daemon is unavailable
  (`open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file
  specified.`). Image build, Compose startup, container health, and in-container
  prediction are not claimed.
- **GitHub Actions execution is not locally verifiable.**
- **No external penetration test** was performed.
- The threshold artifact on disk is still schema `1.0` by design; the code
  supports both `1.0` and `1.1`.
- Phase 2 stops here. No Phase 3 work was started; separate Streamlit Integration Phase 1 work follows.

---

## Streamlit Integration – Phase 1

**Date:** 2026-12-04  
**Scope:** Backend demo-readiness only. No Streamlit app, HTTPX client, UI, or unrelated refactor was implemented.  
**Execution rule:** existing uncommitted changes were preserved; no reset, stash, checkout, or destructive Git operation was used.

### Implemented endpoints

All routes remain below `SMARTPREDICT_API_PREFIX` (default `/api/v1`) and retain the existing global `RequestGuardsMiddleware` authentication policy. In production a non-empty ASCII `SMARTPREDICT_API_KEY` is required and `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true` is rejected. Clients send the key in `SMARTPREDICT_API_KEY_HEADER`, default `X-API-Key`. No key is hardcoded or committed.

| Method | Route | Request | Response | Authentication | Notes |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/api/v1/schema` | none | `SchemaResponse` | global policy | Read-only raw customer input schema derived from loaded `DatasetSpec`. |
| `GET` | `/api/v1/limits` | none | `LimitsResponse` | global policy | Safe public operational limits from active `Settings`. |
| `GET` | `/api/v1/status` | none | `StatusResponse` | global policy | Existing lightweight route retained; `include_in_schema=False` removed; no artifacts loaded. |
| `GET` | `/api/v1/health` | none | `HealthResponse` | global policy | Unchanged readiness behavior. |
| `POST` | `/api/v1/predict` | one raw customer object | `PredictionResponse` | global policy | Unchanged; raw input contract can be discovered at `/schema`. |
| `POST` | `/api/v1/predict/batch` | `{"records": [...]}` | `PredictionResponse` | global policy | Unchanged; min 1; active max `max_batch_records`; no CSV/multipart. |
| `GET` | `/api/v1/model/info` | none | `ModelInfoResponse` | global policy | Unchanged. |

### API contract added

`SchemaResponse` contains `schema_version`, `id_column`, `target_column`, `target_required`, `positive_label`, `negative_label`, `feature_names`, `required_fields`, `optional_fields`, `fields`, and `extra_fields_ignored`. Each `SchemaField` contains `name`, `data_type` (`numeric`, `categorical`, `identifier`, `target`), `required`, `model_input`, `allowed_values`, `numeric_range`, and `safe_default`.

Schema behavior:

- `customerID` is required for inference but not a model feature.
- `Churn` is optional at inference; `Yes`/`No` labels are exposed.
- 19 raw model-input fields are derived from `DatasetSpec`; numeric and categorical columns are not manually duplicated.
- numeric ranges and configured categorical domains are passed through where defined; no ranges or categories are invented.
- unexpected columns are reported by the existing validation layer as warnings and ignored.
- `safe_default` is currently `null` because no safe default exists in the source; no training values or customer records are used.
- no artifact paths, secrets, model internals, preprocessor objects, or training data are exposed.

`LimitsResponse` contains `max_batch_records`, `max_request_bytes`, `batch_enabled`, and `supported_prediction_modes`. `max_batch_records` comes from `SMARTPREDICT_MAX_BATCH_RECORDS`; `max_request_bytes` comes from `SMARTPREDICT_MAX_REQUEST_BYTES`; modes are `single` and `batch`. API keys, key-header names, environment, and internal paths are not returned.

`StatusResponse` contains `service: "smartpredict"` and UTC ISO-8601 `checked_at`. The status endpoint is retained for backward compatibility and is now formally documented. `GET /api/v1/health` remains readiness; `/status` is lightweight liveness only.

### Docker healthcheck authentication

`src/smartpredict/deployment/healthcheck.py` now issues `GET` with `Request`, sending `Settings.api_key` in `Settings.api_key_header` when a key is configured, and omitting the key when unauthenticated mode is explicitly enabled. Optional `api_key` / `api_key_header` arguments exist for testing/embedding; no CLI key argument was added. No key is logged. URL scheme validation remains in place.

`docker-compose.yml` passes `SMARTPREDICT_API_KEY_HEADER` (default `X-API-Key`) into the API container while retaining required `SMARTPREDICT_API_KEY`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`, and read-only artifact mounts. No secret values were added. `Dockerfile` did not need changes.

### API documentation

`README.md` documents each existing and new route, method, route, authentication, request parameters, response structure, and error behavior. It documents `SMARTPREDICT_API_KEY_HEADER`, `SMARTPREDICT_MAX_BATCH_RECORDS`, `SMARTPREDICT_MAX_REQUEST_BYTES`, `/api/v1/schema`, `/api/v1/limits`, `/api/v1/status`, and the authenticated healthcheck behavior. `.env.example` documents safe placeholders only.

### Security decisions

- No authentication was weakened; `/schema`, `/limits`, `/status`, `/health`, `/model/info`, prediction, and docs remain behind the same middleware.
- `/schema` uses already loaded `DatasetSpec`, not raw data files, model artifacts, metadata internals, or filesystem paths.
- `/limits` exposes only safe operational values, not secrets or internal configuration.
- `/status` returns only `service` and `checked_at`.
- Docker health authentication uses runtime environment settings, not hardcoded keys.
- No secrets are written to source, docs, logs, or committed examples.
- No Streamlit dependency or dashboard code was added in this phase.

### Changed files

**Modified source/config:**

- `src/smartpredict/api/schemas.py`
- `src/smartpredict/api/routes/endpoints.py`
- `src/smartpredict/deployment/healthcheck.py`
- `docker-compose.yml`
- `.env.example`

**Modified documentation:**

- `README.md`
- `reports/production_readiness/progress_report.md`

**Modified tests:**

- `tests/test_deployment/test_healthcheck.py`

**New tests:**

- `tests/test_api/test_discovery.py`

No existing user work was reset or discarded.

### Tests and quality gates

Targeted new tests:

```text
python -B -m pytest tests/test_api/test_discovery.py tests/test_deployment/test_healthcheck.py -q
22 passed, 2 warnings
```

Full suite:

```text
python -B -m pytest -q
295 passed, 5 warnings

python -B -m pytest -q --cov=smartpredict --cov-report=term-missing
295 passed, 17 warnings
TOTAL 3984 statements 602 missed 798 branches 187 partial 83%
```

Quality gates:

```text
python -B -m ruff check --no-cache .
All checks passed! (exit 0)

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 61 source files (exit 0)

python -B -m compileall -q src tests
(exit 0)
```

Relevant CLI help checks (`prepare_data`, `train`, `optimize`, `explain`, `serve`, `healthcheck`) exit `0`. No warnings were suppressed.

### Remaining limitations

- `safe_default` is `null`; no safe defaults are configured in source.
- `/schema` returns raw form fields and constraints, not transformed feature names; transformed names remain available from `/model/info`.
- `/limits` exposes actual active limits but does not provide client-side rate limiting; no rate-limiting middleware was added.
- `/status` is not readiness; use `/health`.
- `/predict/batch` remains JSON-only, synchronous, atomic/all-or-nothing; no CSV upload, async jobs, streaming, or per-row partial success.
- SHAP, report serving, local explanations, prediction latency, CORS, request IDs, and Streamlit itself are not added in this phase.
- Existing `ExplainabilityError` mapping and other production-hardening questions remain outside Phase 1 unless separately changed.
- **Docker remains NOT VERIFIED.** Docker daemon availability was not checked in this phase; no image build, Compose startup, in-container prediction, or container health result is claimed. The healthcheck fix is covered by static/mocked regression tests only.
- **GitHub Actions execution is not locally verifiable.** No external penetration test was performed.

---

## Streamlit Integration – Phase 2

**Date:** 2026-12-05
**Scope:** Streamlit dashboard MVP only. No backend prediction/training/optimization/preprocessing changes, no SHAP visualization, no new SHAP endpoint, no Docker deployment.
**Execution rule:** existing uncommitted changes preserved; no reset, stash, checkout, or destructive Git operation used. No real credentials committed.

### Architecture

```text
Streamlit → HTTPX Client → FastAPI → SmartPredict Core
```

`dashboard/` is a separate top-level presentation layer. It does not load `joblib`, read model artifacts, import SmartPredict model classes, reimplement preprocessing, recalculate predictions, or bypass FastAPI. All inference uses HTTPX to `POST /api/v1/predict` or `POST /api/v1/predict/batch`. Backend authentication remains `X-API-Key`; no security or validation was weakened. Secrets are server-side Streamlit secrets or environment variables, never UI/URL/log/download content. `X-API-Key` is sent by `SmartPredictApiClient` only. Read-only `st.cache_data` is used for health/status/schema/limits/model info; predictions and uploaded customer data are not cached. `@st.cache_resource` caches only the reusable HTTPX client. Failed calls never become successful predictions.

### Pages implemented

- `dashboard/pages/1_Overview.py` — **Overview**: project description; `GET /health`; `GET /status`; active model; threshold; safe final-test metrics when returned; `GET /schema`; `GET /limits`; supported modes; no fabricated values.
- `dashboard/pages/2_Customer_Prediction.py` — **Customer Prediction**: dynamic schema-driven form; required status; types; allowed categories; numeric ranges; safe defaults only when genuinely present; identifier handling; optional `Churn` not requested; `POST /predict`; completeness/domain pre-check; backend label/probability/threshold output; sanitized API errors.
- `dashboard/pages/3_Batch_Prediction.py` — **Batch Prediction**: UTF-8 CSV upload; pandas parsing; schema-derived required columns; target/extra exclusion; atomic sequential JSON chunks; count + serialized-size limits; 413/validation/failed-chunk handling; original identifiers/order; no partial success/fabrication; output + `POST /predict/batch`; safe CSV download.
- `dashboard/pages/4_Model_Information.py` — **Model Information**: `GET /model/info`; model name/version/type when actually available; feature count; threshold; transformed feature names; safe public metadata; no artifacts/paths/secrets.

### API integration

Uses exact inspected schemas:

- `GET /api/v1/health` → `HealthResponse`.
- `GET /api/v1/status` → `StatusResponse`.
- `GET /api/v1/schema` → `SchemaResponse`/`SchemaField`.
- `GET /api/v1/limits` → `LimitsResponse`.
- `GET /api/v1/model/info` → `ModelInfoResponse`.
- `POST /api/v1/predict` → raw `dict[str, Any]` → `PredictionResponse`.
- `POST /api/v1/predict/batch` → `BatchPredictionRequest {"records":[...]}` → `PredictionResponse`.

`dashboard/api_client.py` methods: `get_health`, `get_status`, `get_schema`, `get_limits`, `get_model_info`, `predict`, `predict_batch`. Configuration: `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_PREFIX`, `SMARTPREDICT_API_KEY`, `SMARTPREDICT_API_KEY_HEADER`, `SMARTPREDICT_CONNECT_TIMEOUT`, `SMARTPREDICT_READ_TIMEOUT`. Reusable `httpx.Client`; connect/read/write/pool timeouts; no redirect; TLS verification; strict JSON. Handles timeouts, connection errors, unexpected HTTP errors, 401/403, 413, 422, unexpected server errors, invalid responses, and actual `{"detail":{"code","message","errors"}}`. Secret redaction; no raw response/traceback rendering. No live backend required for tests. Locked backend threshold remains backend-owned; dashboard uses returned `threshold`, does not override or recalculate. Actual `max_batch_records`/`max_request_bytes` come from `/limits`; chunks use actual compact `{"records":[...]}` byte size. No CSV/multipart backend calls. Backend batch atomicity is represented honestly.

### Separate dependencies and security

- New `dashboard/requirements.txt`: `streamlit`, `httpx`, `pandas`, `pytest`; separate from `requirements.txt` and `requirements-runtime.txt`.
- New `.streamlit/config.toml`; usage stats disabled; no static serving.
- New `.streamlit/secrets.toml.example`; no real secret; `.streamlit/secrets.toml` added to `.gitignore`.
- Download CSV contains identifiers/predictions only; no keys/paths/metadata; CSV injection escaped.
- No uploaded customer persistence; no prediction cache; no sensitive metadata rendering.
- `README.md` has dedicated **Streamlit Dashboard** docs: purpose, architecture, installation, config, API key setup, FastAPI/Streamlit commands, pages, CSV requirements, batch limits, security, tests, no public deployment.

### Changed and new files

**Modified**

- `README.md`
- `.gitignore`
- `reports/production_readiness/progress_report.md`

**New dashboard source**

- `dashboard/__init__.py`
- `dashboard/app.py`
- `dashboard/config.py`
- `dashboard/api_client.py`
- `dashboard/logic.py`
- `dashboard/batch.py`
- `dashboard/processing.py`
- `dashboard/data.py`
- `dashboard/formatting.py`
- `dashboard/requirements.txt`
- `dashboard/pages/1_Overview.py`
- `dashboard/pages/2_Customer_Prediction.py`
- `dashboard/pages/3_Batch_Prediction.py`
- `dashboard/pages/4_Model_Information.py`
- `dashboard/components/__init__.py`
- `dashboard/components/metrics.py`
- `dashboard/components/forms.py`
- `dashboard/components/charts.py`

**New tests**

- `dashboard/tests/__init__.py`
- `dashboard/tests/test_api_client.py`
- `dashboard/tests/test_dashboard_logic.py`

**New Streamlit configuration**

- `.streamlit/config.toml`
- `.streamlit/secrets.toml.example`

### Tests and quality gates

Environment after installing separate dashboard dependencies locally: `streamlit==1.68.0`, `httpx==0.28.1`, `pandas==2.3.0`. `pip` reported an unrelated `pyppeteer 2.0.0` websockets conflict in this global environment; dashboard tests and smoke checks still passed. No warnings suppressed. No live FastAPI backend or real credentials used for dashboard tests.

```text
python -B -m pytest dashboard/tests -q
30 passed, 1 warning

python -m streamlit --version
Streamlit, version 1.68.0

python -c "import dashboard.app; print('dashboard import smoke ok')"
dashboard import smoke ok

python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('dashboard/app.py', default_timeout=10); at.run(); print('AppTest smoke ok'); print('exception:', len(at.exception))"
AppTest smoke ok; exception: 0
```

Full quality gates (after dashboard files added):

```text
python -B -m pytest -q
295 passed, 5 warnings

python -B -m pytest dashboard/tests -q
30 passed, 1 warning

python -B -m ruff check --no-cache .
All checks passed! (exit 0)

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 61 source files (exit 0)

python -B -m mypy --config-file pyproject.toml dashboard --ignore-missing-imports
Success: no issues found in 20 source files (exit 0); unused-section note only

python -B -m compileall -q src tests dashboard
(exit 0)
```

No test is skipped or weakened. Dashboard tests use `httpx.MockTransport`, no live API/credentials. Core test suite remains separate; full `pytest` target is `tests`, while dashboard tests run as `python -m pytest dashboard/tests -q`. **Docker remains NOT VERIFIED**; no Docker deployment or container runtime claim in this phase. GitHub Actions not locally verified; no external penetration test.

---

## Comprehensive audit and remediation

**Date:** 2026-12-05  
**Full audit evidence:** `comprehensive_audit.md`, `remediation_report.md`, `ml_evaluation_review.md`, `security_review.md`.  
**No `production-ready` claim; no known confirmed Critical after remediation; no assertion no bugs remain.**

### Status vocabulary

`IMPLEMENTED`, `TESTED`, `VERIFIED`, `PARTIALLY VERIFIED`, `NOT VERIFIED`, `NOT IMPLEMENTED` — one value per component below.

| Component | Status | Evidence / residual |
|---|---|---|
| Data ingestion/validation | VERIFIED | `load_csv`, `validate_dataset`, independent real-data reproduction; no silent repair/drop; 7043/21/0 errors/1 `BLANK_NUMERIC`; 11 `TotalCharges`. |
| Split integrity | VERIFIED | seed42/0.70/0.15/0.15; 4930/1056/1057; class counts; zero overlap; union7043; persisted indices. |
| Training-only preprocessing | VERIFIED | split first; `fit_transform` train only; same serialized `ColumnTransformer`; `remainder=drop`. |
| Cross-validation no leakage | VERIFIED | `StratifiedKFold`; fold-local `Pipeline`; train-only; no test; `NopPruner`; failed trials. |
| Optuna no test contamination | VERIFIED | train+validation only; `test_split_evaluated=false`; optimized candidate not deployed; no new expensive run. |
| Four-model comparison | VERIFIED | actual artifacts + independent reconstruction; `roc_auc` maximize; no test; no metric switch. |
| XGBoost statistical superiority | NOT VERIFIED | delta .0005799; paired 10k bootstrap95 `[-.0101473,+.0109186]` includes zero; no claim. |
| Threshold `.46` policy | VERIFIED | validation only; weighted .25/.50/.25; min precision .60; `>=`; saved=API=dashboard; no test retune; hypothetical costs. |
| Final test `n=1057` reproduction | VERIFIED | exact 8 metrics + `[[687,89],[129,152]]`; no refit; threshold unchanged. |
| Test-set sealing history | PARTIALLY VERIFIED | excluded from current selection; prior reports inspected it; no modifications; future claims need new sealed data. |
| Probability output | VERIFIED | positive-class `predict_proba`, class index, finite `[0,1]`, nullable; no independent prediction. |
| Calibration acceptance | NOT VERIFIED | Brier/log-loss + bins; no calibrator; no claim calibrated. |
| SHAP explainability | VERIFIED | source + artifacts; no new SHAP API; not causality; no dashboard SHAP; test not used. |
| Artifact schema/integrity | VERIFIED | 2.0; 5 components; runtime; SHA256; no silent rebuild; no model change. |
| Artifact authenticity | NOT IMPLEMENTED | checksums not signature/provenance; external trust root needed. |
| Fresh core process import | VERIFIED | `create_app`, saved artifact-compatible pinned env; no artifact mismatch changes. |
| FastAPI auth | VERIFIED | `X-API-Key`, hmac, default/production; no bypass; no weakening; live 401/200. |
| API schema/limits/status/health | VERIFIED | `/schema`, `/limits`, `/status`, `/health`, `/model/info`, predictions; actual local calls. |
| Structured API errors | VERIFIED | envelope, sanitized, statuses; no silent failed prediction. |
| Request/batch limits | VERIFIED | actual bytes, Content-Length, chunked, max records; no oversized fake output. |
| Correct healthcheck | VERIFIED | `/api/v1/health` + key; no `/health`; actual `healthcheck_exit=0`. |
| Streamlit architecture | VERIFIED | server-side `dashboard` + HTTPX + FastAPI; no artifacts/model/preprocessing/prediction reimplementation. |
| Streamlit pages | VERIFIED | Overview, Customer Prediction, Batch Prediction, Model Information. |
| Dynamic schema form | TESTED | backend `/schema`, no target, safe defaults null, no duplicate feature list; backend authoritative. |
| CSV batch correctness | TESTED | duplicate headers/IDs, missing/invalid, order, no fake, atomic chunks count+UTF8 size, safe download; boundary tests. |
| Batch end-to-end live API | VERIFIED | actual FastAPI + `SmartPredictApiClient`: health, schema, single n=1, batch n=2. |
| Streamlit startup smoke | PARTIALLY VERIFIED | Streamlit1.68 version + AppTest exception0; no actual browser/Docker public deployment; not full UI E2E. |
| Actual Streamlit/API combined app run | PARTIALLY VERIFIED | actual API + `SmartPredictApiClient` + AppTest; no automated full browser interaction. |
| Secrets hygiene | PARTIALLY VERIFIED | no tracked key, no logs/downloads/image; local `.streamlit/secrets.toml` inspected without printing; real-secret rotation human action. |
| `.streamlit/secrets.toml` | PARTIALLY VERIFIED | exists locally, untracked/ignored/not package; contains `SMARTPREDICT_API_KEY`, non-template; no value printed; rotate if real + shared. |
| `.env`/examples | VERIFIED | `.env` absent local; ignored; safe examples; no key committed. |
| `.dockerignore`/wheel | VERIFIED | no `.streamlit`, `dashboard`, `.env`, data, artifacts, tests; no secrets; dashboard separate not in core wheel. |
| API rate limiting/TLS | NOT IMPLEMENTED | proxy/policy required; no external pen test. |
| Per-client auth/scopes/key rotation | NOT IMPLEMENTED | shared key; human ops. |
| Aggregate memory/concurrency bound | NOT IMPLEMENTED | per-request limits only; proxy/resource limits. |
| Fairness/privacy/business validation | NOT VERIFIED | no measured costs/calibration/fairness; no claim. |
| `ExplainabilityError` HTTP mapping | PARTIALLY VERIFIED | currently400; no current API route; no SHAP added; recommended503/500 if route added. |
| `PROJECT_ROOT` installed layout | PARTIALLY VERIFIED | fresh wheel import works; explicit `SMARTPREDICT_CONFIGS_DIR`, `ARTIFACTS_DIR`, `MODELS_DIR`, `REPORTS_DIR` for artifact runs. |
| Shared-env `pip check` | NOT VERIFIED | unrelated `playwright`/`pyppeteer`/`selenium` conflicts; isolated core passes; no project core claim. |
| Full `pytest` | TESTED | `python -B -m pytest -q`: **295 passed, 5 warnings**. |
| Dashboard tests | TESTED | `python -B -m pytest dashboard/tests -q`: **32 passed, 1 warning**; no skips; mocks only. |
| Coverage | TESTED | separate final run; no threshold enforcement; no hidden skip. |
| Ruff | TESTED | `python -B -m ruff check --no-cache .`: all checks passed. |
| Mypy | TESTED | `python -B -m mypy --config-file pyproject.toml`: no issues **82 source files**; no `--ignore-missing-imports` required for core config. |
| Compileall | TESTED | `python -B -m compileall -q src tests dashboard`: exit0. |
| CLI help | TESTED | all six entry points; source + fresh isolated; no warnings suppressed. |
| Streamlit smoke | TESTED | `streamlit --version`; AppTest; no Docker. |
| Wheel build | TESTED | `python -m build --wheel --no-isolation`; contents no secrets/raw/artifacts/dashboard. |
| Isolated wheel install | TESTED | fresh `python -m venv`, no `--system-site-packages`, `pip check`, imports/CLI. |
| Docker build/Compose/container | NOT VERIFIED | Docker daemon unavailable; no claim. |
| GitHub Actions/CI | NOT VERIFIED | workflow updated but not executed; no claim. |
| External penetration test/OSV/pip-audit | NOT VERIFIED | not performed. |
| Future production reliability/monitoring/rollback/drift | NOT IMPLEMENTED | operational work outside audit. |

### Safe fixes applied in comprehensive audit

`REM-001..REM-012` in `remediation_report.md`. Dashboard duplicate CSV header rejection; global duplicate identifier rejection; HTTPX release; `.dockerignore`; Optuna `StudyResult.close` + `close_optuna_storage`; dashboard static checks + separate requirements; Ruff `.`; `pytest` range; CSV construction cleanup. `REM-010/11/12` verification/no security weakening. No model/threshold/training/optimization/preprocessing changes.

### Full quality gates

```text
python -B -m pytest -q # 295 passed, 5 warnings
python -B -m pytest dashboard/tests -q # 32 passed, 1 warning
python -B -m pytest -q --cov=smartpredict --cov-report=term-missing # 295 passed, 5 warnings; TOTAL 4006 statements 604 missed 808 branches 190 partial 83%
python -B -m ruff check --no-cache . # All checks passed!
python -B -m mypy --config-file pyproject.toml # 82 source files
python -B -m compileall -q src tests dashboard # exit0
python -m build --wheel --no-isolation # wheel built; no secrets
```

Known warnings are recorded, not hidden. `ResourceWarning` Optuna SQLite fixed; `anyio`, Starlette, Optuna experimental/user warnings remain; bare AppTest ScriptRunContext warning remains; no `pip` conflict suppression.

### Residual risks / human actions

No `production-ready`. Confirm local `.streamlit/secrets.toml` key ownership and **rotate if real + archive shared**; provide secrets via server env not source; trusted artifacts + signing/provenance; TLS/access control; rate limiting; concurrency/memory limits; retention/privacy; dependency vulnerability + secret scanning; monitoring; backup/rollback; actual Docker + CI + external security verification; fresh sealed evaluation for future model changes; optional `ExplainabilityError` mapping if SHAP HTTP added; no claim no bugs.
