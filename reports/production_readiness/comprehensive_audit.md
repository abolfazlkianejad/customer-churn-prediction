# SmartPredict Comprehensive Audit

**Audit date:** 2026-12-05  
**Repository:** SmartPredict Customer Churn Prediction  
**Baseline commit:** `c86b168` (working tree contains pre-existing uncommitted changes and prior phases)  
**Python observed:** 3.13.4  
**Mode:** evidence-based full repository inspection plus independent runtime checks; no locked model or threshold changes; no fabricated results

## Executive summary

The repository has a strong, well-tested foundation: strict dataset contract, no silent row dropping, training-only preprocessing, train/validation/test separation, deterministic stratified splitting, four explicit classifiers, validation-only model selection, fold-local preprocessing in CV, validation-only threshold optimization, locked threshold inference, a single approved joblib boundary, checksum/runtime artifact checks, sanitized FastAPI errors, secure API-key middleware, actual-byte request limits, safe dashboard HTTPX architecture, and broad tests.

No confirmed Critical security or data-leakage defect remained after remediation in production source. A local `.streamlit/secrets.toml` exists in this working directory/uploaded project archive; it is ignored by Git, not tracked, not copied into the API image, and its contents were not printed. It contains `SMARTPREDICT_API_KEY`, and it is not merely the template value. Because it is present in an uploaded archive, rotate it out-of-band if it is a real credential; human confirmation is required. No actual secret value is recorded in this report.

This does **not** mean “production-ready” or “no bugs remain.” The selected XGBoost advantage over Logistic Regression is small and not established as statistically significant (paired bootstrap CI includes zero). Final test data has been inspected repeatedly in prior reports; a new untouched dataset would be required for future model/policy claims. Docker and external security verification are unavailable. Optuna emits known library warnings. Several remaining risks require operational policy, not silent code changes.

## Stage A — Baseline capture

### Repository inventory

- `src/smartpredict` source-layout package with:
  - `config`: typed Pydantic settings and YAML `DatasetSpec`, `TrainingConfig`, `FeatureConfig`, `OptimizationConfig`, `ThresholdConfig`;
  - `core`: paths, logging, seeds, exceptions;
  - `data`: `load_csv`, `validate_dataset`, `stratified_split`, `run_data_pipeline`;
  - `features`: one `ColumnTransformer`;
  - `models`: registry/factory, `TrainingService`, pipeline, metadata, joblib serialization, validated loader, inference;
  - `evaluation`: metrics, comparison, final test, calibration, plots;
  - `optimization`: `StratifiedKFold`, fold-local preprocessing, Optuna, search-space validation, `analyze_thresholds`, persistence;
  - `explainability`: SHAP `shap_tree`, global/local artifacts;
  - `api`: `create_app`, schemas, `RequestGuardsMiddleware`, artifact dependency, structured errors, all routes;
  - `deployment`: authenticated `urlopen` healthcheck;
  - `cli`: `prepare_data`, `train`, `optimize`, `explain`, `serve`, `healthcheck`.
- `dashboard`: separate top-level Streamlit MVP, one HTTPX client, four pages, pure batch/form logic, tests; no backend changes are made by it.
- `.streamlit`: runtime config, example secrets template, local `secrets.toml` ignored; no committed real secret.
- `tests`: 295 core tests plus 32 dashboard tests.
- `configs`: real `data.yaml`, `train.yaml`.
- `artifacts`: five-component XGBoost bundle, evaluation reports, optimization outputs, SHAP outputs; no raw customer data in package.
- `data`: local real CSV and processed splits; gitignored, not wheel contents.
- `.github/workflows/ci.yml`: source/dashboard compile, Ruff, Mypy, core and dashboard pytest; no CI execution claimed.
- `Dockerfile`, `docker-compose.yml`, `.dockerignore`, reduced `requirements-runtime.txt`; no Docker daemon.
- `reports/production_readiness`: baseline, progress, security, audits, ML review, remediation.

### Git state preservation

Recorded baseline had numerous pre-existing modified/untracked files. No `git reset`, `git clean`, destructive checkout, stash, or overwrite was used. Existing local secrets and artifacts were preserved. New work is limited to source changes, tests, `.streamlit` template/config, `.dockerignore`, `.gitignore`, CI, README, and production-readiness reports. No real credentials added.

### Baseline quality before this audit

- Core baseline: 295 passed after earlier phases; this audit started with 295 passed + 5 warnings.
- Dashboard baseline: 30 passed; this audit added 2 dashboard regressions → 32 passed.
- Ruff clean before audit.
- Mypy clean before audit.
- Docker client present, daemon unavailable.
- `pip check` on the shared global environment reports unrelated `playwright`, `pyppeteer`, `selenium` dependency conflicts. It is not proof of clean core isolation. Fresh isolated core install is separately recorded.

### Independent artifact/ML checks

- Approved loader validates artifacts before `joblib.load`; production `src` has no direct `joblib.load` outside `src/smartpredict/models/loader.py`. Tests use direct joblib for synthetic round trips, which is test-only.
- Fresh `python -m venv` core wheel installation has no broken requirements; imports and CLI help work. Fresh `pip` resolves compatible latest versions, which may not match saved artifact pins; `requirements.txt` / `requirements-runtime.txt` are needed for exact artifact compatibility.
- `python -m build --wheel --no-isolation` succeeds; wheel contains only `smartpredict`, metadata; no dashboard, artifacts, raw data, local secrets, `.env`, or Streamlit secrets.
- `python -m pip check` fresh core environment passed.
- No final `pytest` result inside fresh isolated environment is claimed.

## Stage B — Findings classification

### Confirmed defects found and fixed

| ID | Severity | Finding and evidence | Correction | Regression verification |
|---|---|---|---|---|
| REM-001 | HIGH | `dashboard/batch.py::read_csv_upload` relied on pandas duplicate-header renaming; a duplicate CSV identifier header could be silently turned into `customerID.1`. | Read raw header first, normalize only for duplicate detection, reject duplicate normalized headers; `utf-8-sig`; 25 MiB app check in addition to Streamlit. | `test_csv_duplicate_header_rejected`; CSV tests. |
| REM-002 | HIGH | `process_batch` checked duplicate `customerID` only inside each atomic chunk; sequential chunking could place duplicates in separate backend calls. | Validate all identifiers globally before `make_chunks`; reject duplicates and no predictions called. | `test_csv_duplicate_identifiers_rejected_across_chunks`; `csv_validation`. |
| REM-003 | MEDIUM | Dashboard cached reusable HTTPX resource without explicit release. | `st.cache_resource(on_release=lambda client: client.close())`; `SmartPredictApiClient.close`. | Source + `mypy` + AppTest; API client `with` tests. |
| REM-004 | MEDIUM | `.dockerignore` did not explicitly exclude `.streamlit`, and `dashboard`; Docker did not COPY them but defense in depth was missing. | Exclude `.streamlit` and `dashboard`; secret files remain ignored. | Inspected `Dockerfile`, `.dockerignore`; wheel no secrets. Docker runtime NOT VERIFIED. |
| REM-005 | MEDIUM | Optuna SQLite `ResourceWarning`s indicated no explicit storage disposal in optimization workflow. | `close_optuna_storage`; `StudyResult.close`; `run_optimization_workflow` closes after artifacts; tests close. No warnings suppressed. | Full suite no Optuna SQLite `ResourceWarning`; known `ExperimentalWarning` remains. |
| REM-006 | MEDIUM | Static quality gates didn’t cover all newly separate dashboard package. | Ruff includes `dashboard`; Mypy checks `dashboard`; `streamlit` missing stubs ignored; CI compiles/tests dashboard; separate requirements; avoid `pytest<9` conflict. | Ruff 0; Mypy 82 source; 32 dashboard tests. |
| REM-007 | LOW | `README` quality command scanned only `src tests`. | Use `python -m ruff check .`; document `compileall ... dashboard`. | docs tests; Ruff. |
| REM-008 | LOW | `dashboard/requirements.txt` `pytest<9` conflicted with core `pytest==9.2.0`. | Require `pytest>=8`. | package manifest inspection; pip check fresh core. |
| REM-009 | LOW | `read_csv_upload` `_ = records` / unnecessary construction. | Simplified validation construction. | Ruff. |
| REM-010 | INFORMATIONAL | `model_metadata.json` contains absolute `raw_path`; local explanations contain absolute plot paths; optimization artifacts contain local storage paths. | Not changed internally; public API filters `/model/info`, `/schema`, `/limits`, `/status`, predictions; no report/public artifact endpoint; dashboard safe metadata. | `test_model_info_hides_internal_paths`, `_sanitize_metadata`, secret/path tests. |
| REM-011 | INFORMATIONAL | `ExplainabilityError` currently mapped to HTTP 400 in generic handler. No FastAPI SHAP route exists in current app. | No behavior change; no unrelated SHAP API added. | Route inventory; `app.py`. Document residual. |
| REM-012 | INFORMATIONAL | `.streamlit/secrets.toml` local key present in working directory/archive, not tracked. | `.gitignore`, `.dockerignore`, no printing, no image copy. Recommend human review + rotation if real. | `git ls-files`, `git check-ignore`, TOML key-name/placeholder-only check; no value printed. |

### Confirmed defects intentionally not changed

- **No locked model/threshold changes.** XGBoost remains selected and threshold remains `0.46`.
- **No final-test refitting.** No model retraining was done for this audit.
- **No `joblib` sandbox.** `joblib.load` requires trusted artifacts; checksums are not signatures. No code fix can prove authenticity without an external trust root.
- **No unknown-category rejection weakening.** Raw inference `validate_dataset` rejects unknown categories even though sklearn uses `handle_unknown=ignore` after validation.
- **No numeric blank relaxation.** `TotalCharges` blank numeric warning + training-only imputation remains; other numeric rules unchanged.
- **No automatic Optuna promotion.** `optimized_candidate_deployed=false`, `test_split_evaluated=false`, no new test for optimized candidate.
- **No calibration model.** Existing calibration is descriptive; adding calibration would require a separate validation-only experiment and a new untouched test.
- **No Docker success claim.**
- **No CI success claim.**
- **No public deployment.**
- **No external penetration test.**

### Potential risks not promoted to confirmed defects

- `PROJECT_ROOT` derives from package location; installed non-editable wheels need `SMARTPREDICT_CONFIGS_DIR`, `SMARTPREDICT_ARTIFACTS_DIR`, model/report overrides. No silent source change; operational requirement documented.
- `pip` compatible ranges in `pyproject.toml` vs exact `requirements*.txt`; artifact contract enforces exact critical versions at load. Use pinned requirements for production.
- `PredictionResponse.probabilities` can be `null` in schema; current XGBoost provides probabilities. Frontends must handle null. `evaluate_model` rejects a non-default threshold if no probabilities; inference labels fall back only at default 0.5 semantics as implemented.
- `PredictionError` non-validation maps to 500; `PredictionValidationError` maps to 400; `ExplainabilityError` currently 400 though no route. No silent retry.
- No application rate limiting, TLS, request timeout, per-client identities, audit retention, artifact signing, CSRF for hypothetical browser direct calls. Keep server-side Streamlit + trusted proxy + private network. No weakening to make dashboard work.
- No process-wide memory bound on all concurrent batches; body/record bounds are per request. Use ASGI gateway limits and resource limits.
- No async batch API or per-record partial success; atomic chunks are intentional.
- `Streamlit` `maxUploadSize=25`, dashboard `_MAX_CSV_UPLOAD_BYTES=25MiB`, `st.file_uploader`; no total CSV row limit beyond safe sequential chunks; memory is still needed for pandas. Put proxy upload limits for public deployment. No public mode.
- Current `read_csv_upload` `pd.read_csv` requires a header and valid CSV; no silent header rename. `pandas` malformed rows rejected. No customer upload persistence.
- No formula-injection `st.dataframe` risk because Streamlit renders text; downloadable CSV escapes formula-leading cells.
- `safe_default` is `null`; no unsafe defaults invented.
- No `/api/v1/429` handling in backend; dashboard handles `429` as generic sanitized API error. No `X-RateLimit` contract.
- `StatusResponse` is lightweight, not readiness; `/health` is readiness.
- `GET /schema` and `/limits` require artifacts/lifespan for schema but `/limits` itself does not use artifacts.
- No explicit `GET /api/v1/health` `/health` alias; previous 401 `/health` was a healthcheck path bug, now versioned + authenticated healthcheck.
- `OPTIONS`/CORS no browser direct calls; no `CORSMiddleware`; Streamlit calls server-side.
- `/docs`, `/redoc`, `/openapi.json` behind auth; `/schema` provides safe raw contract.
- `Explainability` CLI intentionally reads artifacts but uses approved loader; dashboard doesn’t.
- `model_metadata.pre_contract`, `.previous` artifacts not used by serving; not proof of production provenance.
- `reports` and `artifacts` untracked/ignored in clean source; model artifacts must be supplied and verified.

### Severity policy

- **CRITICAL:** confirmed secret exposure, unauthenticated production access, data leakage, arbitrary code loading from untrusted artifacts, or test leakage invalidating locked evaluation. None remaining confirmed.
- **HIGH:** correctness/security/dashboard atomicity defects. All confirmed HIGH items above remediated.
- **MEDIUM:** resource/maintainability/verification limitations. Fixed source issues; operational residual risks recorded.
- **LOW:** hygiene/minor docs. Fixed or documented.
- **INFORMATIONAL:** honest limitations, no direct defect.

## Required checklist

| Area | Evidence / conclusion |
|---|---|
| Full tree inspected | `git ls-files`, source files, dashboard, tests, configs, docs, reports, `.github`, `.dockerignore`, `.gitignore`, packaging |
| Tracked/modified/untracked inspected | `git status --short`; no destructive Git; no user work discarded |
| Python/deps | Python 3.13.4; exact artifact critical versions match; `pyproject`, `requirements*.txt`, dashboard requirements, `pip check`, fresh venv, wheel |
| Ingestion | `load_csv`, encoding, empty file, extension, header normalization/duplicate rejection, raw strings, no silent dropping/repair |
| Validation | `validate_dataset`, `DatasetSchema`, `configs/data.yaml`, ranges, domains, missing, invalid numeric, infinities, duplicate IDs, target, extras, no silent row removal; independent real-data run |
| Split | `stratified_split`, seed 42, `spec.split.seed`, no preprocessing before split, no overlap, union 7043, sizes 4930/1056/1057, class counts, persisted indices; independently verified |
| Leakage | train-only `fit_transform`, fold-local CV, test after selection, no target feature, no customerID, no test tuning/threshold/calibration, optimized candidate not promoted; `customerID` retained only for output |
| Preprocessing | numeric median + `StandardScaler`, categorical most-frequent + one-hot `handle_unknown=ignore`, `remainder=drop`, same saved object, ordered features, no test fit, no duplicate dashboard logic |
| Model | XGBoost `XGBClassifier`, `binary:logistic`, `tree_method=hist`, seed, no arbitrary tuning in audit, no test-derived changes, `predict_proba`, class index |
| Comparison | four candidates, same train/validation/preprocessing, `roc_auc`, maximize, deterministic `(score,name)`, missing last, failures retained, no test comparison, no metric switch; independent paired bootstrap CI |
| CV | `StratifiedKFold(shuffle=true, random_state=seed)`, fresh preprocessor per fold, train-only fold fitting, correct direction, `NopPruner`, failed trials, resource cleanup; no expensive optimization run in audit |
| Threshold | `analyze_thresholds`, validation only, exact grid + baseline .5, `>=`, weights .25/.50/.25, `min_precision>=.60`, no test, eligibility, deterministic max `(score,threshold)`, fallback explicit, `.46`, artifact/API/dashboard consistency, illustrative costs not real economics; independent test not retuned |
| Test | reproduce saved final-test exactly, raw re-split + saved preprocessor/model, no refit, `n=1057`, `pos=281`, threshold .46, confusion and 8 metrics, no hidden stale report; no new claim of untouched future data |
| Calibration | `calibration_summary`, no calibrator, no `predict_proba`=calibrated claim, Brier/log-loss + bins + prevalence baselines; residual |
| Artifacts | schema 2.0, required 5, `feature_names`, `model.classes_`, `n_features_in_`, exact runtime versions, SHA-256, no silent rebuild, `joblib` trusted boundary, no authenticity, no output rebuild in audit |
| API | inventory, `X-API-Key`, `hmac`, production, body limit, atomic batches, raw schema, safe limits, response models, sanitized envelope, no silent errors, actual live checks; no Docker |
| Health | `/api/v1/health`, `/api/v1/status`, `/status` undocumented history now `StatusResponse`, actual healthcheck `GET /api/v1/health`, key, correct `/api/v1`, no `/health` unversioned; `healthcheck_exit=0`; no `/health` public bypass |
| Dashboard | all `dashboard` source/tests, HTTPX, no artifacts/internal model, no duplicate preprocessing, no independent classification, no cached predictions, schema-driven fields, dynamic target exclusion, safe defaults null, safe model view, no secrets, no sensitive downloads |
| Batch | actual JSON not CSV backend, duplicate headers, duplicate IDs, missing/invalid values, target exclusion, order, identifiers, no fake rows, atomic chunks, count + actual UTF-8 serialized size, sequential, `413/422`, no partial success, safe CSV; 32 tests |
| Secrets | no tracked key, `.env`, local `.streamlit/secrets.toml` preserved/ignored, no output, `.dockerignore`, no wheel, server-side Streamlit, no key in UI/URL/download/log; local `SMARTPREDICT_API_KEY` not printed |
| API security | no CORS bypass, no debug, no public model artifact, no secret metadata, no raw errors, no unauthorized `/docs`, `hmac`, production guard, no real secret added |
| Docker | `Dockerfile`, Compose, `.dockerignore`, pinned Python 3.13, no secrets in layers, read-only mounts, non-root, no artifact copy; daemon unavailable **NOT VERIFIED** |
| Resource cleanup | `with`, `httpx.Client.close`, Streamlit release, `matplotlib.close`, Optuna dispose, no raw upload persistence; known `ResourceWarning`s not suppressed; no unclosed production source identified |
| Quality | full tests, coverage, Ruff, Mypy, compileall, CLI help, dashboard tests, AppTest, fresh wheel, no test removal/weakening, no `ResourceWarning` suppression |
| Docs | README `api`, `schema`, `limits`, auth, Streamlit, CSV, security, install/run, testing, Docker honesty; production reports |
| Scope | no Streamlit Phase scope violation now separate Phase; no new SHAP route; no training/optimization/preprocessing/prediction logic changes in dashboard; no Docker implementation in Streamlit phase; no `production-ready` claim |

## Quality-gate evidence

Final exact commands and outputs are recorded in `remediation_report.md`, `progress_report.md`, `security_review.md`, and `ml_evaluation_review.md`. No warning is suppressed. No test was removed or weakened.

## Residual-risk statement

This audit cannot prove “no bugs remain.” Production still requires trusted artifact provenance, strong secret management, TLS, proxy rate limiting, access control, concurrency/resource limits, backup/restore, log privacy, dependency vulnerability monitoring, monitoring/alerting, secret rotation, disaster recovery, a real untouched evaluation set for future claims, and Docker/CI/deployment verification. Shared API key and model-level lack of fairness/privacy/causal guarantees remain. SHAP is correlative model explanation, not causality. Streamlit is not Dockerized or publicly deployed in this phase. The selected XGBoost advantage is not established as statistically significant.
