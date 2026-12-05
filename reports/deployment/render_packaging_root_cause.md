# Render Packaging Root Cause

**Date:** 2026-12-05
**Commit investigated:** `039bcacfaab7f2192dcff225d8fd040fafb24d32`
**Current source state:** local fix applied; **not committed and not pushed**, per instruction.
**Local result:** `ModuleNotFoundError` reproduced by source inspection + fixed at Docker-context level; wheel-level and clean-install verification passed. **Actual Docker image rebuild/runtime not run locally.** No production-ready claim.

## Actual root cause

The failure is **not setuptools package discovery**.

The project has correct src-layout `src/smartpredict/data/` with `__init__.py`, `schema.py`, `loader.py`, `validation.py`, `splitter.py`, `pipeline.py`. `src/smartpredict/models/inference.py` does `from smartpredict.data.schema import DatasetSchema`. `smartpredict/data/__init__.py` itself imports `smartpredict.data.loader`, `.pipeline`, `.schema`, `.splitter`, `.validation`. `smartpredict` has no conflicting root `smartpredict.py`, duplicate `src/smartpredict`, `dashboard` package collision, `setup.py`, `setup.cfg`, `MANIFEST.in`, `package-dir`, `packages`, `namespaces`, `exclude`, or `package.find` override. `pyproject.toml` `[tool.setuptools.packages.find] where=["src"]`, `build-backend="setuptools.build_meta"`, `name=smartpredict`, `version=0.1.0`, `requires-python=">=3.13"`. `src` remains src-layout. No raw `data/` directory is inside `src/smartpredict/data`.

Render’s image traceback `/usr/local/lib/python3.13/site-packages/smartpredict/models/inference.py` and `from smartpredict.data.schema import DatasetSchema` shows `smartpredict.models.inference` was installed but `smartpredict.data` was not in installed distribution. `smartpredict.__file__` in correctly built environment points to `site-packages/smartpredict`, not source. `pip install /tmp/*.whl`, `--no-deps`, no editable `-e`, `PYTHONDONTWRITEBYTECODE`, `PYTHONUNBUFFERED`, no `PYTHONPATH`, no source `PYTHONPATH`, no repo `sys.path`. No arbitrary path fix can substitute for package inclusion.

### Docker context finding

`Dockerfile` builder:

```dockerfile
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip wheel --no-deps --no-build-isolation --wheel-dir /wheels .
```

**`Dockerfile` `COPY src ./src` receives a source tree filtered by `.dockerignore`, applied to the Git checkout.** Before this fix, `.dockerignore` had bare `data`. That excludes `src/smartpredict/data/`, not merely repository-root `data/`. `setuptools` receives no `smartpredict.data`, so its generated wheel omits `smartpredict/data/*`. `setuptools` is working correctly on an incomplete filtered source tree. After fix, `.dockerignore` uses **`/data`**, preserving `src/smartpredict/data`. Raw root `data/`, `*.csv`, `*.parquet`, `*.feather`, `*.db`, `*.sqlite`, `*.sqlite3`, processed datasets, `artifacts`, etc. remain excluded. `.gitignore` raw-data rule `data/` → **`/data/`**, preserving `src/smartpredict/data` from being ignored. No raw datasets copied.

Other candidates investigated:

- **setuptools discovery excludes `smartpredict.data`:** no; actual local wheel includes it; no `exclude`.
- **incorrect `where`/package-dir:** no; `where=["src"]`.
- **unexpected package directory structure:** no; correct `__init__.py`, no `src/src`, no `src/smartpredict/src`.
- **Docker installs different/stale wheel:** no evidence; `.dockerignore` `dist`, `build`, `*.whl`, `*.egg-info`, `.eggs`, `__pycache__`, `*.py[cod]`, `*$py.class`, no `COPY dist`, no `COPY /wheels`, no preinstalled repo `smartpredict`, no `PYTHONPATH`; Docker `pip wheel` output `/wheels`, `COPY --from=builder /wheels/*.whl /tmp/`, `pip install /tmp/*.whl`, `--no-cache-dir`, then `/tmp/*.whl rm`, `pip uninstall pip setuptools wheel`. No editable. Render inspected image shows `site-packages` inference, but no claim about separate Render wheel listing. No `docker build` locally.
- **unexpected build context source tree:** independent causes are `.dockerignore` `data`, `.gitignore` `data/`, and `src/smartpredict/data` being untracked; not `COPY src`, no `COPY .`, no `src` layout change.
- **another packaging configuration overrides:** no; no `setup.py`/`setup.cfg`/`MANIFEST.in`, no `tool.setuptools` `packages`/`package-dir`/`exclude`, no `find-namespace`, no `PYTHONPATH`, no `PYTHONNOUSERSITE` issue in Docker, no `pip install` local repo instead of built wheel, no `pip install -e`, no fake `smartpredict.data`, no stale `.egg-info` source.

### Why previous release report was wrong / insufficient

Prior report `039bcac...` verified **locally built wheel**, source `Dockerfile`, static `.dockerignore`, `COPY src`, and `COPY deployment/bundle`, and claimed packaging fixed. It did not build/inspect **Docker-filtered build context**, did not run actual Docker/Render image in clean environment, and did not test `.dockerignore` `data` shadowing `src/smartpredict/data`. Its `docker compose config --quiet` result is syntax only. Local `python -m build`, `pip wheel`, `sys.path`, `pythonpath=["src"]`, local source imports, local artifacts cannot prove a clean installed wheel. `docker compose config`, `Dockerfile COPY`, `smartpredict.data` local presence, `pip install`, or `pip check` separately do not prove wheel inclusion. The prior **`smartpredict.data` packaging/Docker fix** did not solve the actual filtered-context issue; `/health/live`, `PORT`, `X-API-Key`, artifact integrity, and test gates do not imply `smartpredict.data`. `docker info` was `BLOCKED`, explicitly no Docker runtime claim.

Prior `.dockerignore` previously `data` bare was not exposed by local `python -m build` because `python -m build` reads full working repo; local `pip wheel .` did not apply Docker `.dockerignore`. The local 65-member wheel is `wheel-level`, not `Docker-image-level`, evidence. No previous result erased; corrected now.

## Wheel inspection before / after

### Before fix — local unfiltered build

Command:

```powershell
python -m pip wheel --no-deps --no-build-isolation --wheel-dir C:\Users\BARTARCCC\AppData\Local\Temp\opencode\smartpredict-packaging-before .
```

- `smartpredict-0.1.0-py3-none-any.whl`, **65 members**, no required members removed, **all six required data files `true`**.
- `smartpredict-0.1.0`, `Requires-Python: >=3.13`, `Wheel-Version`, `Root-Is-Purelib`, `Tag`, `METADATA`, `RECORD`, `WHEEL`, `top_level`, `PKG-INFO` safe.
- **Full complete listing inspected**, no secrets/artifacts/raw data; `smartpredict/data/*` present.
- `smartpredict/data/__init__.py`, `schema.py`, `loader.py`, `validation.py`, `splitter.py`, `pipeline.py`, `smartpredict/models/inference.py`, `smartpredict/api/app.py`, `smartpredict-0.1.0.dist-info/...`.
- wheel `sha256=70332a7f437739880e92f489f7cec2fef8b9070643438fa6be8e52e824bcf39f` observed; not source model checksum.
- **Actual Render pre-fix wheel file listing not available locally; not fabricated.** Actual Render traceback + `.dockerignore` source + filtered-context analysis + original local wheel before/after proves inspection results, not claim to have extracted Render's private wheel.

### After fix — `pip wheel` actual distribution

```powershell
python -m pip wheel --no-deps --no-build-isolation --wheel-dir C:\Users\BARTARCCC\AppData\Local\Temp\opencode\smartpredict-packaging-after .
```

- success; `smartpredict-0.1.0-py3-none-any.whl`, **65 members**; `setuptools81.0.0` observed.
- complete after listing inspected; no members removed vs before local; no members added; no `smartpredict.data` removal; `members_removed=[]`, `members_added=[]`.
- `smartpredict/data/__init__.py`, `schema.py`, `loader.py`, `validation.py`, `splitter.py`, `pipeline.py` all `true`.
- `smartpredict/models/inference.py`, `smartpredict/api/app.py`, `smartpredict/__init__.py`, `smartpredict/api/errors.py`, `smartpredict/api/middleware.py`, `smartpredict/models/loader.py`, `smartpredict/models/contract.py`, `smartpredict/config/loader.py`, `smartpredict/config/schema.py`, `smartpredict/config/settings.py`, `smartpredict/core/...`, `smartpredict/evaluation/...`, `smartpredict/features/...`, `smartpredict/optimization/...`, `smartpredict/cli/...`, `smartpredict/deployment/...`, `smartpredict/explainability/...`, `smartpredict/models/...`.
- `Requires-Python >=3.13`, `Name`,`Version`,`METADATA`,`RECORD`,`WHEEL`,`top_level`, `Root-Is-Purelib`, `Tag`, no `X-API-Key`, no `.streamlit`, no `.env`, no secrets, no raw `data`, no model artifacts in wheel. (Model artifacts intentionally separate `/app/deployment/bundle`, not Python wheel package data.)
- `wheel sha256=eaeab80f761c85ecd7c00e637b023dda853665c85e7ace7eaaafe021b9bce321`.
- `python -m build --wheel --no-isolation`, `build/lib`, `smartpredict/data`, `Successfully built smartpredict-0.1.0-py3-none-any.whl`, **65** after.

### `python -m build`

`python -m build --wheel --no-isolation` **PASS**. `build-system` `setuptools>=68`,`wheel`, no `PYTHONPATH`, no editable,  No model artifacts.

## Clean Python 3.13 installation and imports

Fresh `python -m venv`, `Python3.13.4`, `python -m pip install -r requirements-runtime.txt`, `python -m pip install --no-deps wheel`, **no `-e`**, **no `PYTHONPATH`**, `PYTHONPATH` unset, `PYTHONNOUSERSITE=1`, `PYTHONSAFEPATH=1`, `PYTHONNOUSERSITE`, working directory **outside repository**, no source root/implicit `sys.path`. Exact `requirements-runtime` pins, `XGBoost3.1.2`, `scikit-learn1.9.1`, `numpy2.3.5`, `pandas2.3.0`, `joblib1.5.3`, FastAPI, Pydantic, Uvicorn. No `PYTHONPATH` pointing to repo. No `sys.path` modification. No manual `site-packages` source copying.

Exact user checks run (no `X-API-Key`):

```powershell
python -c "import smartpredict; print(smartpredict.__file__)"
python -c "import smartpredict.data; print(smartpredict.data.__file__)"
python -c "from smartpredict.data.schema import DatasetSchema"
python -c "from smartpredict.api.app import create_app"
```

Outputs:

```text
...\site-packages\smartpredict\__init__.py
...\site-packages\smartpredict\data\__init__.py
```

`DatasetSchema` import **PASS**; `create_app` import **PASS**. No `ModuleNotFoundError`. `smartpredict` and `smartpredict.data` resolve installed distribution, not repo. No `create_app()` artifact-startup claim.

**`pip check` note:** not required and **not a Docker step**. In clean runtime-only env it returned **1** because `pyproject` `pyproject.dependencies` includes `matplotlib`, `seaborn`, `shap`, `optuna`, intentionally excluded by `requirements-runtime.txt`. Actual `Dockerfile` `--no-deps` + no `pip check`, and imports still passed. Not hidden, not `noqa`, not warning suppression. No production ready.

## Docker image inspection / validation status

**`BLOCKED`, not `PASS`.** No actual image rebuilt locally. No `docker build`, `docker compose build`, `docker run`, `docker inspect`, `docker history`, image-layer `smartpredict.data`, artifact/secret scan, `PORT`, non-root, health, prediction, or shutdown runtime performed. No Render retry. `docker compose config` not runtime.

`docker info --format '{{.ServerVersion}}'` **exit1**:

```text
open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
```

`Docker CLI` available but no running daemon. Distinguish clearly:

- **wheel-level `PASS`:** actual `pip wheel`, `python -m build`, 65 modules, six data, clean3.13.4 `site-packages`, imports.
- **Docker context static `PASS`:** `/data`, no `src/smartpredict/data`, no `deployment/bundle` exclusion, `COPY src`, `COPY deployment...`.
- **actual Docker `BLOCKED`:** no image listing/installed package runtime.
- user says image builds successfully on Render; original `ModuleNotFoundError` actual; local cannot independently inspect `039bcac` image.

### Required artifacts inside actual image (not fabricated)

Expected after fix `COPY src`, no `src/smartpredict/data` exclusion:

- Python `/usr/local/lib/python3.13/site-packages/smartpredict/data/{__init__,schema,loader,validation,splitter,pipeline}.py`, `models/inference.py`, `api/app.py`; Python `/usr/local/bin/python3.13`, `PYTHON_VERSION=3.13.4` local, image `3.13`, no `3.11`.
- `/app/deployment/bundle/models/best_model.joblib`, `preprocessing_pipeline.joblib`, `model_metadata.json`; `/app/deployment/bundle/reports/model_comparison.json`,`final_test_report.json`; `/app/configs/data.yaml`,`train.yaml`.
- `SMARTPREDICT_MODELS_DIR=/app/deployment/bundle/models`, `SMARTPREDICT_REPORTS_DIR=/app/deployment/bundle/reports`, `SMARTPREDICT_CONFIGS_DIR=/app/configs`, `SMARTPREDICT_ARTIFACTS_DIR=/app/artifacts`, `SMARTPREDICT_API_HOST=0.0.0.0`, `SMARTPREDICT_API_PREFIX=/api/v1`, `SMARTPREDICT_API_PORT=8000`, `PORT`, `SMARTPREDICT_API_KEY`, `X-API-Key`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`.
- model source artifacts are separate; no `COPY artifacts`, `artifacts` `.dockerignore`, no `.dockerignore deployment`, `data` root `/data`, no `deployment/bundle/reports` `reports` shadow; `.dockerignore reports` root `reports`, not `deployment/bundle/reports`. Not actual image verified.

## Root-cause fix (minimal, no arbitrary workaround)

1. `.dockerignore` `data` → **`/data`**. Only raw repository-root `data/` excluded; `src/smartpredict/data/` source package retained. No `!src/smartpredict/data` needed, no `sys.path`, no `PYTHONPATH`, no `COPY src/smartpredict/data` manual extra, no `MANIFEST.in` requirement.
2. `.gitignore` `data/` → **`/data/`**. Raw root data still ignored; `src/smartpredict/data` no shadow. **Ignore-rule correction does not make untracked `src/smartpredict/data` tracked.** After the explicit local `git add`, `git ls-files src/smartpredict/data` returns all six files; no commit or push has occurred.
3. No `pyproject.toml`, `Dockerfile`, `setup.py`, `setup.cfg`, `MANIFEST.in`, package-dir, `packages`, `namespaces`, `exclude`, `PYTHONPATH`, `sys.path`, source `COPY`, `joblib`, `X-API-Key`, auth, model, threshold, metric changes. `COPY src ./src`, `COPY deployment...`, `pip wheel`, `pip install`, `USER app`, `PORT`, healthcheck unchanged.
4. No broad exception hiding `ImportError`, no `try/except ImportError`, no `try/except ModuleNotFoundError`, no `smartpredict.data` stub, no `__init__.py` fake module replacement,  `smartpredict.data.__init__` original retained.
5. `src/smartpredict/data/*` not artifact raw `data`; no raw datasets added; no model artifact regeneration.

## Git tracking prerequisite

**`src/smartpredict/data/` was NOT tracked before this review; all six required package modules are now explicitly staged (`A`).** `git status --short` previously reported `?? src/smartpredict/data/`; `git ls-files src/smartpredict/data` previously returned no paths; `git check-ignore` no longer reports ignore after `/data` + `/data/`, but check-ignore does not prove tracking. `src/smartpredict/data/schema.py` not ignored ≠ tracked. `git ls-tree` at original commit `039bcac...` has no `src/smartpredict/data` entries.

Changing `.gitignore` does **not** add already-created files to the index. Explicit local `git add -- src/smartpredict/data/__init__.py ...` staged `src/smartpredict/data/__init__.py`, `schema.py`, `loader.py`, `validation.py`, `splitter.py`, `pipeline.py`; `git ls-files` now returns all six. `.dockerignore`, `.gitignore`, packaging tests, and this report staged separately. **No commit or push performed.** Remote `ModuleNotFoundError` remains not remotely verified until these staged files are committed and pushed by the user; no remote claim.

## Regression protection

Added `tests/test_deployment/test_distribution_packaging.py` (not removing tests; no warning suppression):

- `test_actual_wheel_contains_all_smartpredict_modules`: calls `setuptools.build_meta.build_wheel(str(output))` actual wheel; temp output; no `PYTHONPATH`, no editable, no local import substitution; `zipfile.ZipFile`; `REQUIRED_PACKAGE_MODULES`; `missing=[]`; `Name`, `Version`, `Requires-Python`; `smartpredict.data` all; `smartpredict.models.inference`,`smartpredict.api.app`. **Would fail if `smartpredict.data` omitted again.** `setuptools` existing build requirement, no new dependency.
- `test_dockerignore_does_not_exclude_smartpredict_data_or_required_bundle`: `/data`, no bare `data`, no `src/smartpredict/data`, no `deployment/bundle`, `COPY src`, `COPY deployment/bundle/models`, `COPY deployment/bundle/reports`.
- existing `test_dockerignore_keeps_runtime_secrets_and_dev_artifacts_out_of_context` updated `data`→`/data`; `.env`,`.env.*`,`.git`,`!.env.example`,`tests`,`notebooks`,`artifacts`,`requirements-dev`, raw secret exclusions remain. No test removal.

Focused `test_distribution_packaging + test_deployment_configuration` **12 passed**; total **307**.

## Regression testing actual results

No retraining, no model artifact change, no `artifacts` regeneration, no `X-API-Key` weakening, no threshold change `0.46`, no model params, no evaluation metric changes,  No secret printed.

```text
python -B -m pytest -q
307 passed, 5 warnings; exit 0

python -B -m pytest dashboard/tests -q
32 passed, 1 warning; exit 0

python -B -m pytest tests/test_documentation.py -q
3 passed, 1 warning; exit 0

python -B -m ruff check --no-cache .
All checks passed!; exit 0

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 82 source files; exit 0

python -m pip wheel --no-deps --no-build-isolation ...
PASS; 65 members

python -m build --wheel --no-isolation
PASS; 65 members

clean Python3.13.4 install + four imports
PASS
```

An intermediate full run `306 passed + 1 existing test expecting bare data failed`; original test not deleted, expected pattern updated to `/data`; final full **307**. `pip check` extra **exit1 intentionally omitted extras** recorded, not called success. Existing warnings `CallSpec2`, `StarletteDeprecationWarning`, Optuna, `use_container_width`,

## Remaining deployment blockers

- Local Docker unavailable; actual rebuild/Render rerun needed. `render.yaml` unchanged.
- No commit/push per instruction; local `.dockerignore`, `.gitignore`, tests, report only.
- Docker runtime + image-layer artifact/secret scan + `/health/live`, `/api/v1/health`, `X-API-Key`, `PORT`, `0.0.0.0`, `USER app`, read-only artifacts still `NOT VERIFIED`.
- No `production-ready`,
