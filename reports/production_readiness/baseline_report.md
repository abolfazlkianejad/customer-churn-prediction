# SmartPredict Production Readiness — PHASE 0 Baseline Report

**Phase:** Phase 0 — Baseline and change safety  
**Date:** 2026-12-01  
**Repository:** `C:\Users\BARTARCCC\Desktop\Customer Churn Prediction`  
**Phase status:** Complete  
**Application code modified in Phase 0:** No  
**Files created in Phase 0:** `reports/production_readiness/baseline_report.md`

This report records the actual current state before remediation. All commands below were executed against the working tree as it existed at the start of Phase 0. No application code, tests, configuration, Docker files, or model artifacts were changed.

---

## 1. Git safety and repository state

### 1.1 Current commit

```text
c86b168201f91024851e4f22a46889e73ab77f96 2026-11-24T22:11:46+03:30 Resolve README merge conflict
```

### 1.2 Git status captured before creating this report

```text
 M configs/train.yaml
 M scripts/inference_smoke.py
 M src/smartpredict/api/app.py
 M src/smartpredict/api/dependencies.py
 M src/smartpredict/api/routes/endpoints.py
 M src/smartpredict/cli/train.py
 M src/smartpredict/config/loader.py
 M src/smartpredict/config/schema.py
 M src/smartpredict/config/settings.py
 M src/smartpredict/evaluation/metrics.py
 M src/smartpredict/evaluation/service.py
 M src/smartpredict/models/artifacts.py
 M src/smartpredict/models/metadata.py
 M src/smartpredict/models/pipeline.py
 M src/smartpredict/optimization/pipeline.py
 M src/smartpredict/optimization/study.py
 M src/smartpredict/optimization/threshold.py
 M tests/test_api/test_api.py
 M tests/test_cli_train.py
 M tests/test_config.py
 M tests/test_config_loader.py
 M tests/test_deployment/conftest.py
 M tests/test_deployment/test_deployment.py
 M tests/test_evaluation/test_metrics.py
 M tests/test_models/test_training_pipeline.py
 M tests/test_optimization/test_optimization_pipeline.py
 M tests/test_optimization/test_study.py
 M tests/test_optimization/test_threshold.py
?? scripts/refresh_final_report.py
?? src/smartpredict/api/errors.py
?? src/smartpredict/evaluation/final_report.py
?? src/smartpredict/models/contract.py
?? tests/test_api/test_api_security.py
?? tests/test_deployment/test_contract_loader.py
?? tests/test_deployment/test_final_report.py
?? tests/test_models/test_contract.py
```

The working tree contains 28 modified tracked files and 8 untracked source/test files from prior work. `reports/` did not exist at the start of Phase 0. No reset, stash, checkout, or destructive Git operation was performed.

### 1.3 Diff summary

`git diff --stat` reported:

```text
28 files changed, 1027 insertions(+), 107 deletions(-)
```

Git also reported line-ending warnings of the form `LF will be replaced by CRLF the next time Git touches it` for the modified working-copy files. No line-ending conversion was performed in Phase 0.

### 1.4 Repository structure summary

The project is a `src`-layout Python package:

- `src/smartpredict/core` — exceptions, paths, logging, seeding.
- `src/smartpredict/config` — YAML loaders, typed schema, environment settings.
- `src/smartpredict/data` — loading, validation, splitting, data pipeline.
- `src/smartpredict/features` — preprocessing.
- `src/smartpredict/models` — training, inference, metadata, artifact contract.
- `src/smartpredict/evaluation` — metrics, comparison, plots, final report re-score.
- `src/smartpredict/optimization` — Optuna study, cross-validation, threshold analysis.
- `src/smartpredict/explainability` — SHAP service.
- `src/smartpredict/api` — FastAPI app, schemas, dependencies, routes, errors.
- `src/smartpredict/deployment` — dependency-free container health probe.
- `src/smartpredict/cli` — data preparation, training, optimization, explainability, serving.
- `tests/` — mirrored package-oriented test suite.
- `artifacts/` — model bundle, reports, plots, optimization outputs, explainability outputs.
- `configs/` — `data.yaml` and `train.yaml`.
- `Dockerfile`, `docker-compose.yml`, `requirements*.txt`, `pyproject.toml`, `README.md`.

No `.github/` directory exists. `.gitignore:3` currently ignores `.github/`.

---

## 2. Python runtime

Executed:

```text
python -B -c "import sys; print(sys.version); print(sys.executable)"
```

Result:

```text
3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]
C:\Users\BARTARCCC\AppData\Local\Programs\Python\Python313\python.exe
```

`pyproject.toml:10-19` declares support for Python `>=3.11` with classifiers for 3.11, 3.12, and 3.13. The saved artifact contract records Python `3.13.4` / major-minor `3.13` (`artifacts/models/model_metadata.json:363-374`). The Docker base image is documented in `README.md:610-613` as `3.11-slim-bookworm`, Python `3.11.14`.

This mismatch is an initial Critical blocker and is recorded in Section 9.

---

## 3. Important installed dependency versions

Executed using `importlib.metadata.version()` for each distribution.

| Package | Installed version |
|---|---:|
| numpy | 2.3.5 |
| pandas | 2.3.0 |
| scikit-learn | 1.9.1 |
| joblib | 1.5.3 |
| xgboost | 3.1.2 |
| matplotlib | 3.10.8 |
| seaborn | 0.13.2 |
| shap | 0.54.1 |
| fastapi | 0.165.0 |
| pydantic | 2.13.3 |
| pydantic-settings | 2.16.3 |
| PyYAML | 6.0.3 |
| uvicorn | 0.54.0 |
| optuna | 5.1.0 |
| pytest | 9.2.0 |
| httpx | 0.28.1 |
| ruff | 0.17.6 |
| mypy | 2.4.1 |
| anyio | 4.13.0 |
| starlette | 1.10.0 |
| pytest-cov | **NOT INSTALLED** |
| coverage | **NOT INSTALLED** |

`pytest_cov` and `coverage` are also not importable, even though coverage tooling is declared in `requirements-dev.txt:4-8` and `pyproject.toml:37-45`. Coverage was therefore not measured in Phase 0.

### 3.1 Critical serialization versions

The five critical serialization versions required by `src/smartpredict/models/contract.py:24-30` match both the saved artifact metadata and the active host runtime:

| Package | Artifact metadata | Active host |
|---|---:|---:|
| numpy | 2.3.5 | 2.3.5 |
| pandas | 2.3.0 | 2.3.0 |
| scikit-learn | 1.9.1 | 1.9.1 |
| joblib | 1.5.3 | 1.5.3 |
| xgboost | 3.1.2 | 3.1.2 |

### 3.2 `requirements-runtime.txt` vs active environment

`requirements-runtime.txt` contains 29 exact pins. Thirteen do not match the active host environment:

| Package | Runtime pin | Active host |
|---|---:|---:|
| annotated-types | 0.8.0 | 0.7.0 |
| anyio | 4.16.0 | 4.13.0 |
| click | 8.5.1 | 8.3.3 |
| idna | 3.20 | 3.11 |
| narwhals | 2.29.0 | 2.26.0 |
| packaging | 26.3 | 25.0 |
| python-dateutil | 4.0.0 | 2.9.0.post0 |
| pytz | 2026.6 | 2025.2 |
| scipy | 1.17.1 | 1.18.1 |
| threadpoolctl | 3.8.0 | 3.6.0 |
| typing-extensions | 4.16.0 | 4.15.0 |
| typing-inspection | 0.4.5 | 0.4.2 |
| tzdata | 2026.6 | 2025.2 |

These mismatches are in transitive/non-critical packages. They do not invalidate local artifact loading, but they reinforce that dependency sources are not yet a single source of truth. Dependency reconciliation is scheduled for Phase 6.

---

## 4. Test baseline

Executed:

```text
python -B -m pytest -q -p no:cacheprovider
```

Result:

```text
219 passed, 5 warnings in 56.04s
```

No tests failed. The `-p no:cacheprovider` flag was used to avoid writing a new `.pytest_cache` during the baseline.

### 4.1 Active warnings

| # | Warning | Cause |
|---:|---|---|
| 1 | `PytestRemovedIn10Warning` | `anyio/pytest_plugin.py:14` imports deprecated `_pytest.python.CallSpec2`; will be removed in pytest 10. |
| 2 | `StarletteDeprecationWarning` | `fastapi/testclient.py:1`; Starlette reports `httpx` with `starlette.testclient` is deprecated and expects `httpx2`. |
| 3 | `ExperimentalWarning` | `src/smartpredict/optimization/study.py:312`; Optuna `plot_optimization_history` is experimental. |
| 4 | `ExperimentalWarning` | `src/smartpredict/optimization/study.py:321`; Optuna `plot_param_importances` is experimental. |
| 5 | `UserWarning` | `src/smartpredict/optimization/study.py:321`; target and region quantiles selected the same trials in one optimization test, producing equal parameter importances. |

No warnings were suppressed during Phase 0. Warning investigation is scheduled for Phase 6.

---

## 5. Static checks

### 5.1 Ruff

Executed:

```text
python -B -m ruff check --no-cache .
```

Result:

```text
E501 Line too long (91 > 88)
  --> tests\test_config_loader.py:65:89

E501 Line too long (89 > 88)
  --> tests\test_deployment\test_final_report.py:64:89

Found 2 errors.
```

Ruff is **not clean** at baseline. These are legitimate formatting violations in recently added tests and are scheduled for Phase 7.

### 5.2 Mypy

Executed:

```text
python -B -m mypy --cache-dir=C:\Users\BARTARCCC\AppData\Local\Temp\opencode\mypy_phase0
```

Result:

```text
Success: no issues found in 58 source files
```

The Mypy cache was written outside the repository.

### 5.3 Python compilation

Executed a read-only in-memory `compile()` pass over all `.py` files under `src/`, `scripts/`, and `tests/`.

Result:

```text
compiled=96 syntax_errors=0
```

### 5.4 Entry-module imports

Successfully imported:

- `smartpredict.api.app`
- `smartpredict.cli.train`
- `smartpredict.cli.serve`
- `smartpredict.cli.optimize`
- `smartpredict.cli.explain`
- `smartpredict.cli.prepare_data`
- `smartpredict.optimization.pipeline`
- `smartpredict.evaluation.final_report`

Result:

```text
imported 8
```

### 5.5 Coverage

Coverage was **not measured** because neither `pytest-cov` nor `coverage` is installed. This is not a passing coverage result. Coverage installation, execution, and threshold enforcement are scheduled for Phase 7 and Phase 9.

---

## 6. Docker availability and configuration

### 6.1 Docker availability

| Command | Result |
|---|---|
| `docker --version` | `Docker version 28.3.3, build 980b856` |
| `docker compose version` | `Docker Compose version v2.39.2-desktop.1` |
| `docker info --format "{{.ServerVersion}}"` | Failed: cannot connect to `//./pipe/dockerDesktopLinuxEngine` |

The Docker client and Compose plugin are installed, but the Docker daemon/engine is unavailable. Therefore:

- No Docker image was built in Phase 0.
- No container was started.
- No container health check was executed.
- No Docker image size was measured.
- No container-level API request was executed.

Docker deployment status at baseline: **NOT VERIFIED**.

### 6.2 Dockerfile summary

Current relevant configuration:

- `Dockerfile:2` — pinned MCR mirror base image digest.
- `Dockerfile:5,28` — builder and runtime stages share that base.
- `Dockerfile:34-43` — production environment settings; `SMARTPREDICT_ARTIFACTS_DIR=/app/artifacts`, `SMARTPREDICT_MODELS_DIR=/app/artifacts/models`.
- `Dockerfile:49-50` — runtime requirements installed with `--no-deps`.
- `Dockerfile:52-55` — wheel installed with `--no-deps`; pip/setuptools/wheel removed.
- `Dockerfile:57` — only `configs` copied into runtime.
- `Dockerfile:59-65` — non-root user UID/GID 10001.
- `Dockerfile:69-70` — healthcheck via `python -m smartpredict.deployment.healthcheck`.
- `Dockerfile:72` — API starts with `python -m smartpredict.cli.serve`.

No artifacts are copied into the image. `.dockerignore:67-68` excludes `artifacts`.

### 6.3 Docker Compose summary

Current relevant configuration:

- `docker-compose.yml:9-19` — production environment variables; no API key.
- `docker-compose.yml:20-21` — port 8000 published.
- `docker-compose.yml:22-23` — only `artifacts/models` mounted read-only at `/app/artifacts/models`.
- `docker-compose.yml:24-29` — container healthcheck.

No reports directory is mounted. No `SMARTPREDICT_REPORTS_DIR` override is configured.

---

## 7. Artifact status

### 7.1 Required artifact components

The contract at `src/smartpredict/models/contract.py:31-43` requires five components:

1. `best_model`
2. `preprocessor`
3. `metadata`
4. `comparison`
5. `final_test`

Resolved host paths and sizes:

| Label | Host path | Exists | Bytes |
|---|---|---:|---:|
| best_model | `artifacts/models/best_model.joblib` | Yes | 307,876 |
| preprocessor | `artifacts/models/preprocessing_pipeline.joblib` | Yes | 7,469 |
| metadata | `artifacts/models/model_metadata.json` | Yes | 12,829 |
| comparison | `artifacts/reports/model_comparison.json` | Yes | 4,944 |
| final_test | `artifacts/reports/final_test_report.json` | Yes | 3,743 |

### 7.2 Local contract validation

Executed via the project’s own validation functions:

| Check | Result |
|---|---|
| `validate_metadata_schema()` | OK |
| `validate_runtime_compatibility()` | OK |
| `verify_bundle_integrity()` | OK |

Recorded SHA-256 checksums:

| Label | SHA-256 |
|---|---|
| best_model | `92b3f6d6975a1582226a3de16c0c29d1fff92bd11035d9f54a61b638474000c2` |
| preprocessor | `56166a0a2ac2b0131872af697a91a8428cbb0803e4ce7734b1c7a08acdea448f` |
| comparison | `d54e4cbe509f0f1ab11fa7572240cc15d4396589d9a479b180d399e7d8673e55` |
| final_test | `dd00b7b7db7a8443cea092951e2bdc6a3f88bd808b7a68e99c25d280e67506c6` |

The host bundle is internally consistent.

### 7.3 Threshold and optimization state

| Artifact | Value |
|---|---|
| `artifacts/models/model_metadata.json` threshold | `0.46`, source `validation` |
| `artifacts/reports/final_test_report.json` threshold | `0.46` |
| `artifacts/optimization/threshold_analysis.json` | schema `1.0`, selected `0.46` |
| `optimized_candidate_deployed` | `False` |
| Optimization `test_split_evaluated` | `False` |
| Final policy re-evaluated at | `2026-11-27T14:46:42.427086+00:00` |

The saved threshold policy is currently consistent at `0.46`. No accidental Optuna promotion is present.

The stale `threshold_analysis.json` schema is a Phase 3 issue; it must not be fabricated.

### 7.4 Container path expectation

With container-equivalent environment variables applied:

```text
artifacts_dir = /app/artifacts
models_dir    = /app/artifacts/models
reports_dir   = /app/artifacts/reports
```

Expected bundle paths in the container:

```text
/app/artifacts/models/best_model.joblib
/app/artifacts/models/preprocessing_pipeline.joblib
/app/artifacts/models/model_metadata.json
/app/artifacts/reports/model_comparison.json
/app/artifacts/reports/final_test_report.json
```

Compose currently provides only the first three through `docker-compose.yml:23`. The two report files are not mounted and are not copied into the image. This is an initial Critical blocker.

---

## 8. Initial blockers

| ID | Blocker | Evidence | Status at baseline |
|---|---|---|---|
| C1 | Saved bundle requires Python 3.13; documented Docker image uses Python 3.11. Contract rejects mismatch before deserialization. | `artifacts/models/model_metadata.json:363-374`, `src/smartpredict/models/contract.py:134-152`, `Dockerfile:2,28`, `README.md:610-613` | **Open — Critical** |
| C2 | Compose mounts only `artifacts/models`; required reports under `artifacts/reports` are absent from container. | `docker-compose.yml:22-23`, `Dockerfile:57`, `.dockerignore:67-68`, `src/smartpredict/models/contract.py:31-43,195-202`, `configs/train.yaml:75-84` | **Open — Critical** |
| H8 | Ruff fails with two E501 violations. | `tests/test_config_loader.py:65`, `tests/test_deployment/test_final_report.py:64` | **Open — High** |
| ENV-1 | Docker daemon unavailable; deployment cannot be built, started, health-checked, or sized. | `docker info` connection failure | **Open — validation limitation** |
| ENV-2 | Coverage tooling absent; coverage not measured. | `pytest-cov`/`coverage` not installed or importable | **Open — validation limitation** |
| DEP-1 | Dependency declarations diverge across `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `requirements-runtime.txt`, and Docker wheel metadata. | Section 3.2; `pyproject.toml:20-45` | **Open — Medium/High** |
| DOC-1 | README contains stale metrics, hashes, threshold caveat, pruner description, test counts, and container success claims. | Prior audit cross-check; current artifact values in Section 7.3 | **Open — High** |

Additional high-priority issues carried into remediation:

- H1 — API authentication disabled by default while port 8000 is published.
- H2 — Request-size guard trusts only `Content-Length`; no true byte counting or rate limiting.
- H3 — Non-API entry points deserialize pickles without the API’s validation boundary; nested metadata contract checks happen after deserialization.
- H4 — Training CLI defaults to threshold `0.5`; retraining can silently replace the saved `0.46` policy.
- H5 — README accuracy.
- H6 — Custom `configs_dir` ignored by artifact loading.
- H7 — API error response schema inconsistent.

---

## 9. Phase 0 conclusion

The actual baseline is:

- Pytest: **219 passed, 5 warnings**.
- Ruff: **2 errors**.
- Mypy: **passed, 58 source files**.
- Compilation: **96 files, 0 syntax errors**.
- Entry imports: **8/8 passed**.
- Coverage: **not measured; tooling absent**.
- Docker: **client available, daemon unavailable; deployment NOT VERIFIED**.
- Local artifact bundle: **valid and internally consistent**.
- Container artifact delivery: **incomplete** due to missing reports mount.
- Python runtime alignment: **broken** between saved artifacts and documented image.

No application code was changed. The repository’s existing uncommitted work remains intact.

Proceeding to Phase 1 is permitted under the remediation plan; Phase 1 must resolve C1 and C2 while preserving strict artifact validation and existing tests.
