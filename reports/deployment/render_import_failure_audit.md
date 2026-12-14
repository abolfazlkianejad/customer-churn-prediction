# Render Import Failure Audit

**Date:** 2026-12-05
**Commit audited:** `c70883af7b9b6214693400afbc30f2285c156b08`
**Current source:** local audit plus clean `git archive` of committed `c70883a…`; no editable install or `PYTHONPATH`.
**Result:** `smartpredict.data` fixed in `c70883a…`; next failure `smartpredict.api.errors` has same root class. **No source file removed/renamed fake, no `sys.path`, no broad exception, no packaging hack.** No commit, push, staging, or Render deployment. No model/auth/security changes. No secret values.

## Exact root cause and evidence

Render `c70883a…` reports:

```text
ModuleNotFoundError: No module named 'smartpredict.api.errors'
/usr/local/lib/python3.13/site-packages/smartpredict/api/app.py
from smartpredict.api.errors import error_detail, sanitize_public_text
```

`smartpredict.api.app` is present in installed `site-packages`, but `smartpredict/api/errors.py` is absent. `app.py` tracked in committed source imports `smartpredict.api.errors`, but no `src/smartpredict/api/errors.py` exists in `c70883a…` source or its freshly built wheel. The imported functions `error_detail`, `sanitize_public_text` require a real `errors.py`, not an empty/stub module.

### `src/smartpredict/api/errors.py`

**It exists in current local working tree.** Contents inspected: standard-library `re`, `typing.Any`, `__future__.annotations`, `future`; imports `ArtifactError`, `ConfigurationError`, `DataValidationError`, `ExplainabilityError`, `PredictionError`, `PredictionValidationError`, `SmartPredictError` from **`smartpredict.core.exceptions`**; defines `_WINDOWS_PATH`, `_UNIX_PATH`, `_TRACEBACK_FILE`, `_MAX_MESSAGE_LENGTH`, `ERROR_CODES`, `sanitize_public_text`, `sanitize_public_message`, `error_detail`. `smartpredict.core.exceptions` is tracked. No missing internal imports. `errors.py` is not deleted/renamed in current work; no `__init__.py` replacement. It was **never part of committed `c70883a…`**.

**Git tracking:**

```text
src/smartpredict/api/errors.py exists locally = yes
git status --short = ?? src/smartpredict/api/errors.py
git ls-files src/smartpredict/api/errors.py = [] (not in Git index)
git ls-tree -r --name-only c70883a… src/smartpredict/api = no errors.py
git ls-tree ... 039bcac… = no errors.py in previous committed `c70883a…` source; local working source unaffected
git check-ignore -v src/smartpredict/api/errors.py = no match, exit 1
.gitignore has no `api`, `api/errors`, `*.py`, `src`, or `smartpredict` exclusion
.dockerignore has no `api`, `api/errors`, `*.py`, `src`, or `smartpredict` exclusion; root /data / artifacts do not match it
not staged; no commit/push in this task
```

`src/smartpredict/api` tracked files include `__init__.py`, `app.py`, `dependencies.py`, `middleware.py`, `routes/__init__.py`, `routes/endpoints.py`, `schemas.py`, not `errors.py`. `app.py`, `dependencies.py`, `middleware.py`, `schemas.py`, `routes`, `smartpredict.core.exceptions`, `smartpredict.models` required API files otherwise tracked in committed source; no claim `app.py` untracked. `c70883a…` added only six `smartpredict.data` files, not `api.errors`. `git log -1 --stat` confirms exactly. `git check-ignore` no match does not prove tracking. The original `.gitignore` data issue is separate; **this failure is untracked required source + fresh clone**, not setuptools omitting an existing source file.

### Why `smartpredict.data` no longer fails but `api.errors` does

`c70883a…` explicitly staged/committed `src/smartpredict.data` six modules. `src/smartpredict.api.app` now gets past `smartpredict.data`, then hits `smartpredict.api.errors`. This is sequential import discovery, not evidence `data` fix regressed. Render `c70883a…` `smartpredict.models.inference` resolves `site-packages/smartpredict/models/inference.py`, exactly matching installed layout; no `PYTHONPATH` source tree required.

## Complete source vs wheel comparison

Fresh wheel `pip wheel --no-deps --no-build-isolation`, **not relying on wheel build success**. `setuptools.build_meta`, `src` layout, `[tool.setuptools.packages.find] where=["src"]`, no `setup.py`, `setup.cfg`, `MANIFEST.in`, `package-dir`, `packages`, `namespaces`, `exclude`, `PYTHONPATH`. No `.dockerignore` exclusion `src`, `*.py`, `smartpredict`, `api`, `errors.py`. `__pycache__`, `.pyc`, `.egg-info` ignored in comparison; no generated `.py`.

### Committed clean `c70883a…`

Built from `git archive` temp source, no untracked local files:

```text
source_python_modules=56
wheel_python_modules=56
wheel_members=60
smartpredict.api.errors_present=false
source-to-wheel missing_count=0
```

**Important:** `missing_count=0` only compares files in the incomplete committed source tree to wheel. **`smartpredict.api.errors` is not part of that source tree**, and tracked `app.py` imports it. Also, `smartpredict.models.loader` source is not in clean c708 but `api.dependencies` imports it. `source/wheel=56` does **not** mean complete importable package. Wheel `smartpredict-0.1.0`, `Requires-Python>=3.13`, `Root-Is-Purelib`, `Tag=py3-none-any`, `METADATA`,`RECORD`,`WHEEL`,`top_level`,  No secrets.

### Current local source after no packaging edits

Fresh current wheel `python -m pip wheel`, complete `python -m build --wheel --no-isolation`, and `zipfile.ZipFile` inspection:

```text
source_python_modules=61
wheel_python_modules=61
wheel_members=65
smartpredict.api.errors_present=true
missing_count=0
complete_missing_module_list=[]
```

All Python under `src/smartpredict`, **including `src/smartpredict.api.errors`**, present; no `.pyc`, raw data, secrets, or extra generated `.py`; metadata `smartpredict0.1.0`, `Requires-Python>=3.13`. **Local current-source wheel completeness passes. Fresh committed `c70883a…` does not.**

### Complete missing required-module list on `c70883a…`

Source-to-wheel list `[]`, but unresolved **`smartpredict.*` imports vs clean committed source/wheel** yield **5**, not just `api.errors`:

1. `smartpredict.api.errors`
2. `smartpredict.models.loader`
3. `smartpredict.models.contract`
4. `smartpredict.evaluation.final_report`
5. `smartpredict.evaluation.final_test_report`

Supporting source/import evidence:

- `src/smartpredict/api/app.py` → `smartpredict.api.errors`
- `src/smartpredict/api/dependencies.py` → `smartpredict.models.loader`
- `src/smartpredict/models/loader.py` → `smartpredict.models.contract`
- `src/smartpredict/models/artifacts.py` → `smartpredict.models.contract`
- `src/smartpredict/evaluation/__init__.py`, `smartpredict.models.training`, `smartpredict.models.pipeline` → `smartpredict.evaluation.final_report`, `smartpredict.evaluation.final_test_report`
- `smartpredict.models` package imports `smartpredict.models.training`, so API startup can reach these
- all five currently exist locally, **not tracked in `c70883a…`**, absent from its fresh wheel
- `git ls-files --others --exclude-standard src/smartpredict` returns exactly those five currently untracked Python source files (plus no model data); no additional `smartpredict.data` now missing.
- `smartpredict.api.errors` is first failure in traceback; **fixing only it would expose `smartpredict.models.loader` next.**

No other complete-module omission found in current local source vs current wheel; no claim no further runtime import error until clean full app startup. No `smartpredict.api.errors` fake; actual `safe error` module retained.

## `smartpredict.api.errors` wheel evidence

Current `pip wheel`, `python -m build`, clean `pip install` wheel `names` contains `smartpredict/api/errors.py`; `zipfile` read no secrets; `api.errors.__file__` `...site-packages/smartpredict/api/errors.py`. Clean **c708** wheel does not contain it. No stale current `dist` source in clean `c708`, no `PYTHONPATH`, no editable.

## Clean Python 3.13 installation reproduction

Python **3.13.4**, `python -m venv` outside repository, `requirements-runtime.txt`, `python -m pip install --no-deps wheel`, no `-e`, no editable, no `PYTHONPATH`, `PYTHONPATH` unset, `PYTHONNOUSERSITE=1`, `PYTHONSAFEPATH=1`, no user site, no repo root, no `sys.path`. Working dir outside repository. No `pip install` current source. `requirements-runtime` doesn't include `smartpredict`, so no old project wheel dependency; no stale `dist` copy in clean c708; no `PYTHONPATH`.

Current-source wheel clean install **all requested imports PASS**, exact module origins:

```text
python -c "import smartpredict.api.errors; import smartpredict.api.app; import smartpredict.api.dependencies; import smartpredict.models.inference; import smartpredict.cli.serve"
```

```text
smartpredict.api.errors -> site-packages/smartpredict/api/errors.py
smartpredict.api.app -> site-packages/smartpredict/api/app.py
smartpredict.api.dependencies -> site-packages/smartpredict/api/dependencies.py
smartpredict.models.inference -> site-packages/smartpredict/models/inference.py
smartpredict.cli.serve -> site-packages/smartpredict/cli/serve.py
```

**No import failures current source.** `create_app` not called in clean minimal runtime artifact/startup test; no artifact claim.

### Full package import smoke tests

**Required API smoke PASS on actual Docker-equivalent runtime set:** exact `smartpredict.api.errors`, `smartpredict.api.app`, `smartpredict.api.dependencies`, `smartpredict.models.inference`, `smartpredict.cli.serve`, `from smartpredict.api.app import create_app`; no artifact access at import.

Dynamic `pkgutil.walk_packages` + `importlib.import_module`, clean installed wheel, no `PYTHONPATH`:

```text
runtime-only requirements-runtime:
modules_discovered=53
full_package_import_pass=false
failures=smartpredict.cli.explain, smartpredict.cli.optimize, smartpredict.explainability, smartpredict.optimization
reason=intentionally omitted `matplotlib`/`shap` optional extras; not missing `smartpredict.*` packaging modules
```

In separate complete Python3.13.4 environment with pinned `matplotlib==3.10.8`, `seaborn==0.13.2`, `shap==0.54.1`, `optuna==5.1.0`, `scipy`, etc.:

```text
modules_discovered=60
import_failures=[]
full_package_import_pass=true
```

**Do not claim full-extra imports in actual Docker runtime-only image.** Exact required API modules pass in runtime-only. Packaging regression `create_app` symbol check source/wheel.

## Docker installation investigation

`Dockerfile`, `requirements-runtime.txt`, `pyproject.toml`, `.dockerignore`, `.gitignore`, `docker-compose.yml` inspected. No `docker build` local. No `docker run`.

- builder `Python3.13` digest-pinned, pinned `pip25.3`,`setuptools83`,`wheel46.3`; `COPY pyproject README`; **`COPY src ./src`**; `python -m pip wheel --no-deps --no-build-isolation --wheel-dir /wheels .`
- runtime `requirements-runtime.txt`, `pip install --no-cache-dir --no-deps`; `COPY --from=builder /wheels/*.whl /tmp/`; `pip install --no-cache-dir --no-deps /tmp/*.whl`; `rm`; no `COPY` local `dist`, no `COPY site-packages`, no editable, no `PYTHONPATH`, no `sys.path`; no `pip install smartpredict` remote old package; `requirements-runtime` doesn't install `smartpredict` separately; no `pip cache`; no `pip uninstall smartpredict`, not needed on fresh image.
- no arbitrary site-packages copy; no `docker cache` assumption. `PIP_NO_CACHE_DIR`, `PYTHONDONTWRITEBYTECODE`, no `docker` no.
- `/usr/local/lib/python3.13/site-packages`, nonroot `app`, `WORKDIR /app`, `PYTHON_VERSION=3.13` image, local3.13.4, artifact3.13. `SMARTPREDICT_CONFIGS_DIR=/app/configs`, `SMARTPREDICT_MODELS_DIR=/app/deployment/bundle/models`, `SMARTPREDICT_REPORTS_DIR=/app/deployment/bundle/reports`, `SMARTPREDICT_ARTIFACTS_DIR=/app/artifacts`; `COPY configs`, five bundle `COPY`, read-only recommended.
- `.dockerignore` `/data`, raw datasets, `artifacts`, `dist`, `build`, `*.whl`, `*.egg-info`, caches, `.git`, secrets, no `src/smartpredict/api/errors`, no `src/smartpredict.models.loader`, no `src/smartpredict.models.contract`, no `src/smartpredict.evaluation.final*`, no `deployment/bundle`.
- **source tracking is separate from `.dockerignore`.** `.gitignore` no match for five; still not in `c70883a…` Git tree.

### `docker info` / actual image status

`docker info --format '{{.ServerVersion}}'` **exit1**, `open //./pipe/dockerDesktopLinuxEngine...`. No Docker daemon. **Actual Docker image `BLOCKED`; image contents/runtime `NOT VERIFIED`.** Wheel-level vs Docker distinction explicit. Render itself in `c70883a…` supplied actual runtime traceback, which confirms `api.errors` missing in that remote image, not a local fabricated claim. No actual `c708` local image listing.

## Root cause fix / tracking requirement

**No source packaging configuration change was made**, because no setuptools defect found. The local fix is a real `errors.py`, plus four other real tracked-in-future modules; current source wheel works. **For remote Render, all five untracked required source files must be explicitly staged/committed in a future authorized commit**, especially `src/smartpredict/api/errors.py`, then fresh `c708`-like committed source rebuilt. No `git add` in this task. No commit/push. No `.dockerignore`/`.gitignore` additional change needed.

### Regression protection update

`tests/test_deployment/test_distribution_packaging.py` `test_actual_wheel_contains_all_smartpredict_modules` now:

- builds actual `setuptools.build_meta.build_wheel` in temp;
- `source_root=PROJECT_ROOT/src/smartpredict`;
- dynamically collects **all `**/*.py`**, excludes `__pycache__`;
- `source_modules={smartpredict/<relative>}`;
- explicitly `assert (source_root/api/errors.py).is_file()`;
- explicitly `assert "smartpredict/api/errors.py" in source_modules`;
- `zipfile.ZipFile` `names`; explicitly `assert "smartpredict/api/errors.py" in names`;
- `missing=sorted(source_modules-names); assert not missing`;
- checks metadata `Name`,`Version`,`Requires-Python`;
- `smartpredict.data`, `smartpredict.models.inference`, `smartpredict.api.app`, `smartpredict.core`, `smartpredict.api.errors` no longer silently omitted;
- **would fail `smartpredict.api.errors` omission again**; on clean committed `c70883a…`, explicit source assert fails before wheel masking; no `sys.path`,

Other packaging tests unchanged, `.dockerignore`,`.gitignore`, data six regression preserved.

## Exact files changed in this task

1. `tests/test_deployment/test_distribution_packaging.py` — dynamic all-module + explicit `smartpredict.api.errors` regression. **No package source file modified.**
2. `reports/deployment/render_import_failure_audit.md` — this report.

No `.dockerignore`, `.gitignore`, `Dockerfile`, `pyproject.toml`, `requirements*`, `src/smartpredict/api/errors.py`, `models/loader.py`, `models/contract.py`, `evaluation/final_report.py`, `evaluation/final_test_report.py`, model artifacts, `configs`, `deployment/bundle`, `dashboard`, `X-API-Key`, `SMARTPREDICT_ALLOW_UNAUTHENTICATED`, threshold `0.46`, `XGBoost` params, metrics changed. No `sys.path`, no fake `errors`, no broad `except`,  No `git add`, no staged files, no commit/push.

## Regression testing actual results

No retraining/artifact regen/no model metric changes/no security changes. `python -B`,

```text
python -B -m pytest tests/test_deployment/test_distribution_packaging.py -q
2 passed, 1 warning

python -B -m pytest -q
307 passed, 5 warnings

python -B -m pytest dashboard/tests -q
32 passed, 1 warning

python -B -m pytest tests/test_documentation.py -q
3 passed, 1 warning

python -B -m ruff check --no-cache .
All checks passed!

python -B -m mypy --config-file pyproject.toml
Success: no issues found in 82 source files

python -m pip wheel --no-deps --no-build-isolation ...
PASS; smartpredict-0.1.0; 61 source + 61 wheel; 65 members; api.errors present

python -m build --wheel --no-isolation
PASS; api/errors.py; 61 source + 61 wheel; 65 members

clean Python3.13.4 wheel install + full import smoke tests
PASS; site-packages origins; no PYTHONPATH/editable
```

Existing `PytestRemovedIn10Warning`, `StarletteDeprecationWarning`, Optuna warnings retained; no suppression.

## Remaining limitations / blockers

**Additional staged-only verification finding:** committed src/smartpredict/core.exceptions lacks PredictionValidationError, which smartpredict.api.errors imports; class exists only in pre-existing unstaged src/smartpredict/core/exceptions.py. Clean staged-index wheel reached ImportError, although source-to-wheel module count and all tests on current working source passed. Per restrictions it was **not staged or modified**; future release review must include that required change explicitly.



- **Remote Render not re-tested**; no Render deploy. **Committed `c70883a…` lacks required tracked modules.** Future explicit stage + user-authorized commit/push + clean rebuild needed;
- **Actual Docker image `BLOCKED` no daemon**; wheel-level `PASS` not image-level `PASS`.
- Existing unrelated user changes preserved;
-
