# Phase 1 Baseline — Before Any Changes in This Task

**Captured:** 2026-12-05  
**HEAD:** `c86b168201f91024851e4f22a46889e73ab77f96`  
**No edits had been made in this task when measurements were taken.**

## Repository and Git

- Git repository: yes; `.git` retained and required.
- Tracked files at baseline: **100**.
- `git status --porcelain=v1` lines at baseline: **70**.
- Substantial pre-existing uncommitted user work is present. No reset, checkout, stash, clean, commit, push, or discard occurred.
- Existing `reports/production_readiness/baseline_report.md`, `final_operational_verification.md`, audits, and source artifacts are preserved.
- No actual secret value is recorded in this report.

## Baseline size (bytes)

| Measure | Bytes |
|---|---:|
| Total repository including `.git` | 855,455,307 |
| Total excluding `.git` | 855,225,328 |
| `.git` | 229,979 |
| Estimated source/documentation/artifact bytes excluding `.git`, `.venv`, caches, `build`, `dist`, and `*.egg-info` | 14,453,196 |

Generated files observed before changes:

- `.venv`: present.
- `__pycache__`: **7842** `.pyc` entries counted.
- `.pytest_cache`: **5** files.
- `.mypy_cache`: **34** files.
- `.ruff_cache`: **13** files.
- `build`: **77** files.
- `dist`: **1** file.
- `src/smartpredict.egg-info`: present.
- `.coverage`: present at repository root.

Largest source/artifact outside generated environments observed at baseline: `artifacts/optimization/optuna_study.json`, 7,221,552 bytes. Largest repository files overall are inside `.venv`; full safe size listing was captured outside the repository in temporary baseline output.

## Required runtime artifacts

Read-only inspection found required artifacts retained in this working repository:

- `artifacts/models/best_model.joblib`
- `artifacts/models/preprocessing_pipeline.joblib`
- `artifacts/models/model_metadata.json`
- `configs/data.yaml`
- `configs/train.yaml`
- `artifacts/models/.gitkeep`
- `artifacts/plots/.gitkeep`
- `artifacts/reports/.gitkeep`

Additional evaluation, explainability, optimization, raw/processed dataset, notebook, report, and cache outputs were observed. No model artifact, preprocessing artifact, dataset, history, or generated evaluation artifact was deleted or modified for cleanup.

## Baseline documentation/configuration

- `README.md`: 67,867 bytes; no `docs/` directory at baseline.
- `.gitignore`, `.dockerignore`, `.env.example`, `.streamlit`, `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `requirements*.txt`, `dashboard`, and `.github/workflows/ci.yml` inspected without printing local secrets.
- Local `.streamlit/secrets.toml`, `.streamlit/config.toml`, and `.streamlit/secrets.toml.example` exist; only template contents are read; local secret presence is not proof of tracking or safe history.
- Model threshold is **0.46**; no retraining or threshold change authorized.
