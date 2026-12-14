# Phase 1 — Repository Cleanup Report

**Date:** 2026-12-05  
**Baseline:** `phase1_baseline_report.md`, captured before any edits in this task.  
**Phase status:** **PARTIALLY VERIFIED** — ignore rules and preservation verified; no unsafe deletion performed; no clean portfolio ZIP required.

## Policy applied

- Preserve all existing user changes and local credentials.
- Preserve `.git`, source, tests, documentation, datasets, model artifacts, preprocessing artifacts, and generated evaluation evidence.
- Do not use `git reset`, `git clean`, destructive checkout, stash, history rewriting, artifact deletion, or removal of tests.
- Do not treat generated caches as source, but do not delete them merely to make `git status` look cleaner.
- Keep generated caches and `.venv` ignored.
- Keep actual model artifacts explicitly available in the working repository; do not blindly ignore or package all `artifacts`.
- Keep `.streamlit/secrets.toml` local and ignored; keep placeholder-only template.
- Keep model artifacts out of Docker build context and supply them at runtime through read-only mounts.
- Exclude generated docs/reports and development outputs from Docker image where they are not needed by inference.
- No actual secret value is printed.

## `.gitignore`

Required exclusions verified with `git check-ignore -v`:

- `.venv/`, `venv/`
- `__pycache__/`, `*.py[cod]`, `*.pyo`, `*.py.class`
- `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`
- `.coverage`, `.coverage.*`, `htmlcov/`, `coverage.xml`
- `build/`, `dist/`, `*.whl`, `*.egg-info/`, `.eggs/`
- `.env`, `.env.*`, exception `!.env.example`
- `.streamlit/secrets.toml`, exception `!.streamlit/secrets.toml.example`
- `.idea/`, `.vscode/`, `.DS_Store`, `Thumbs.db`, `.gitattributes`
- `*.log`, `*.tmp`, `*.temp`, `*.bak`, `*.swp`, `*.swo`, `*~`
- local SQLite `*.db`, `*.sqlite`, `*.sqlite3`, raw `*.csv`, `*.parquet`, `*.feather`
- generated `artifacts/` outputs are ignored for Git safety; existing artifacts are **not deleted**, and required inference artifacts remain in the working tree. No blanket claim is made that artifacts are committed.

Added minor `*.swo` and `*~` editor/temporary exclusions. No other `.gitignore` behavior removed.

## `.dockerignore`

Required exclusions verified by inspection:

- `.git`, `.gitignore`, `.gitattributes`, `.github`
- `.venv`, `venv`, `env`, `ENV`
- `__pycache__`, `*.py[cod]`, `*.pyo`, `*.py.class`
- `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.coverage`, `htmlcov`, `coverage.xml`
- `build`, `dist`, `*.whl`, `*.egg-info`, `.eggs`
- `notebooks`, `tests`, `.ipynb_checkpoints`, `.idea`, `.vscode`
- `data`, `*.csv`, `*.parquet`, `*.feather`, `*.db`, `*.sqlite`, `*.sqlite3`
- `.env`, `.env.*`, `.streamlit`, `dashboard`
- `!.env.example` retains placeholder example if needed; `!.env.example` does not retain any real local `.env`
- `*.log`, `*.tmp`, `*.temp`, `*.bak`, `*.swp`, `.DS_Store`, `Thumbs.db`
- `artifacts` runtime artifacts are not baked in; Compose mounts `artifacts/models` and `artifacts/reports` read-only
- `scripts`, `requirements-dev.txt`, `tests`, `reports`, `docs`, development-only outputs excluded

Added `reports` and `docs`. Files actually required by `Dockerfile` (`pyproject.toml`, `README.md`, `requirements-runtime.txt`, `src`, `configs`) are not excluded.

## Removed files and directories

**None removed.** No important source file, test, dataset, model artifact, preprocessing artifact, Git history, local secret, generated report, cache, `.venv`, `build`, `dist`, or `.git` path was deleted. No files were moved or overwritten except the explicitly updated `.gitignore`, `.dockerignore`, and newly created reports in this task.

## Preserved files

- `.git/`
- `.github/workflows/ci.yml`
- `.streamlit/config.toml`
- `.streamlit/secrets.toml` (local, untracked, unread/unprinted, unmodified)
- `.streamlit/secrets.toml.example`
- `.env.example`; local `.env`, if present, preserved
- `README.md`, `pyproject.toml`, `requirements*.txt`, `Dockerfile`, `docker-compose.yml`
- `configs/`, `src/`, `tests/`, `dashboard/`, `data/`, `notebooks/`
- `artifacts/models/best_model.joblib`
- `artifacts/models/preprocessing_pipeline.joblib`
- `artifacts/models/model_metadata.json`
- `artifacts/models/model_metadata.json.pre_contract.json`
- `artifacts/models/.gitkeep`, `artifacts/plots/.gitkeep`, `artifacts/reports/.gitkeep`
- `artifacts/reports/final_test_report.json`, `model_comparison.json`, `validation_report.json`, other existing reports
- `artifacts/plots/*`, `artifacts/explainability/*`, `artifacts/optimization/*`
- all existing uncommitted work and `reports/production_readiness/*`

## Important artifacts retained

| Artifact | Purpose | Action |
|---|---|---|
| `artifacts/models/best_model.joblib` | Locked XGBoost inference model | retained; no retraining or modification |
| `artifacts/models/preprocessing_pipeline.joblib` | fitted preprocessing contract | retained; no modification |
| `artifacts/models/model_metadata.json` | model/schema/threshold metadata | retained; threshold remains 0.46 |
| `artifacts/reports/final_test_report.json` | sealed final-test evidence | retained |
| `artifacts/reports/model_comparison.json` | validation model comparison | retained |
| `artifacts/reports/dataset_metadata.json`, `split_metadata.json`, `validation_report.json` | data/split provenance | retained |
| `artifacts/plots/*.png` | existing evaluation visuals | retained |
| `artifacts/explainability/*` | existing SHAP evidence | retained |
| `artifacts/optimization/*` | existing optimization evidence | retained |
| `artifacts/models/.gitkeep`, `artifacts/plots/.gitkeep`, `artifacts/reports/.gitkeep` | documented directory structure | retained |
| `configs/data.yaml`, `configs/train.yaml` | data/model contracts | retained |
| `data/*` | user dataset and processed splits | retained; not added to Docker or Git |

Artifacts are **ignored for Git hygiene**, not proof that they are tracked in Git. This phase did not add them, and users still need required local artifacts or run documented training/preparation commands. Docker runtime expects artifacts mounted from a trusted host path; **no claim is made that a fresh checkout contains model binaries**.

## Before / after repository size

Sizes are observed byte sums, not source-code line counts; pre-existing uncommitted files are included. Generated-cache counts are not exact tracked-file counts. No before/after cleanup deletion occurred.

| Measure | Before | After Phase 1 edits | Delta |
|---|---:|---:|---:|
| Total including `.git` | 855,455,307 | 855,468,480 | +13,273 bytes (new reports/edits) |
| Total excluding `.git` | 855,225,328 | 855,238,501 | +13,273 bytes |
| Estimated clean source/docs/artifacts excluding generated environments/caches/build/dist | 14,453,196 | 14,466,369 | +13,273 bytes |
| `.git` | 229,979 | 229,979 | 0 |
| Tracked files | 100 | 100 | 0 |

Generated baseline counts before edits: `.venv` 20,417 files; `__pycache__`/`.pyc` 7,842; `.pytest_cache` 5; `.mypy_cache` 34; `.ruff_cache` 13; `build` 77; `dist` 1. `src/smartpredict.egg-info` also exists. These are ignored generated outputs, not source.

## Clean source distribution / portfolio ZIP

No optional portfolio ZIP was created; a **clean source distribution** is documented by ignore rules rather than claiming an exported archive was verified. The working repository is not physically stripped of generated directories because removing user/generated content would exceed safe scope. `.git`, `.venv`, caches, build/dist, secrets, generated artifacts/reports, tests in Docker, and unnecessary local files are excluded from appropriate Git/Docker outputs. If an archive is later created manually, verify it contains no `.git/`, `.venv/`, `__pycache__/`, `build/`, `dist/`, local secrets, caches, raw local outputs, or `.git` metadata; do not claim verification without actually inspecting it.

## Final repository size and largest remaining files

After edits, safe measurement outside `.git`:

- total including `.git`: **855,468,480 bytes**
- total excluding `.git`: **855,238,501 bytes**
- `.git`: **229,979 bytes**
- clean source/docs/artifacts estimate excluding generated environments/caches/build/dist/`*.egg-info`: **14,466,369 bytes**

Largest files outside `.git`, from baseline ordering (no contents printed):

1. `.venv/Lib/site-packages/xgboost/lib/xgboost.dll` — 106,728,960 bytes
2. `.venv/Lib/site-packages/numpy.libs/libscipy_openblas64_-9e3e5a4229c1ca39f10dc82bba9e2b2b.dll` — 20,403,712
3. `.venv/Lib/site-packages/scipy.libs/libscipy_openblas-197ee2fc9b4d071f7e048078cac74115.dll` — 20,262,912
4. `.venv/share/jupyter/nbextensions/pydeck/index.js.map` — 19,430,889
5. `.venv/Lib/site-packages/pydeck/nbextension/static/index.js.map` — 19,430,889
6. `.venv/Lib/site-packages/pyarrow/arrow.dll` — 19,271,404
7. `.venv/Lib/site-packages/pyarrow/arrow_flight.dll` — 15,126,528
8. `.venv/Lib/site-packages/pyarrow/arrow_compute.dll` — 10,125,312
9. `.venv/Lib/site-packages/PIL/_avif.cp313-win_amd64.pyd` — 7,890,944
10. `artifacts/optimization/optuna_study.json` — 7,221,552

Largest relevant retained artifact outside `.venv` is `artifacts/optimization/optuna_study.json`; no artifact cleanup recommendation is applied without separate verification. The largest **source** file is not claimed without a separate source-only measurement.

## Unresolved cleanup issues

- Existing generated `.venv`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `build`, `dist`, `.egg-info`, `.coverage`, caches, local artifacts, data, notebooks, reports, and local secrets remain physically present because deletion was not authorized and safe regeneration cannot remove user state automatically.
- Artifacts are ignored but not tracked in Git; fresh source checkout inference requires separately supplied trusted artifacts.
- No portfolio ZIP was built in this phase; no ZIP exclusion scan can be claimed.
- Git history and real secret history are audited separately in `final_security_audit.md`; no history rewrite occurred.
- CRLF conversion notices on existing Windows files may occur; no line-ending rewrite was performed.
