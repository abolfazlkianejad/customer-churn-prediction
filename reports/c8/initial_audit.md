# C8 Initial Audit

## Scope

Audited branch `main`, HEAD `8c959bdd8cbb07f5070f2c4789b0037abbc6dfc7`. Preserved user-owned changes: modified `pyproject.toml` and `requirements.txt`; untracked `.github/`, `reports/deployment/`, `reports/production_readiness/`, C5/C6/C7 outputs, C6/C7 scripts, feature modules and tests. Production bundle hashes unchanged (`92B3F6D6975A...`, `56166A0A2AC2...`). All C8 outputs are confined to `reports/c8/` and `artifacts/c8/`.

## Evidence inspected

- Split: `artifacts/reports/split_metadata.json` — stratified 70/15/15, seed 42, 4,930/1,056/1,057, class counts 1,308/3,622, 280/776, 281/776.
- Dataset: `data/raw/telco_customer_churn.csv` SHA-256 `16320c9c...`, 7,043x21; `telco_customer_churn_cleaned.csv` is a derived copy with reformatted `MonthlyCharges` and 11 `TotalCharges` blanks set to `0`, not an independent dataset.
- C5: documentation tests (`tests/test_documentation.py`) validate report references and local links; docs were corrected for threshold trade-off and pins.
- C6: `scripts/c6_experiments.py`, `src/smartpredict/c6_features.py`, `tests/test_c6_features.py`, `reports/optimization/*`, `reports/optimization/c6_bundle/*`.
- C7: `scripts/c7_experiments.py`, `src/smartpredict/c7_features.py`, `tests/test_c7_features.py`, `reports/c7/*`, `artifacts/c7/candidate_bundle/*`.
- Feature wrappers: `C6Preprocessor` / `C7Preprocessor` coerce numeric strings, apply row-wise features, and fit impute/scale/encode inside the supplied rows only.
- Evaluation reports: `artifacts/reports/final_test_report.json`, C6/C7 comparison JSONs, C7 benchmark/ensemble/calibration/threshold results.
- Tests: prior full suite 334 passed; Ruff passed on C7 files after cleanup.

## Structured findings

| Finding | Severity | Evidence | Impact | Recommended Action |
|---|---|---|---|---|
| Historical test split was inspected in C5/C6/C7 and is not an untouched holdout | High | C6/C7 reports contain multiple test evaluations; `c7_final_comparison.json` uses test as confirmation | Any test-based winner selection would be biased | Exclude test from all C8 selection; use development OOF only |
| C6 bundle metadata did not record feature-group/preprocessing flags | Medium | `reports/optimization/c6_bundle/models/model_metadata.json` has params and 66 names but not groups/scale/collapse | Exact C6 bundle not reproducible from metadata alone | C7 bundle records full config; C8 must do the same |
| C7 ensemble initially double-counted XGBoost as a base member | Medium | Initial `c7_ensemble_results.json` members list; corrected by targeted recompute | Weighted/soft results were distorted before correction | Final C7 result uses unique members; audit trail documented |
| C7 SMOTENC initially failed because `customerID` remained in the sampling frame | Medium | Earlier `c7_imbalance_results.json` errors; fixed by selecting declared feature columns | Early SMOTENC results invalid | Final results recomputed; SMOTENC rejected on PR-AUC |
| CatBoost created untracked `catboost_info/` in repo root | Low | Git status after C7 run | Output outside authorized C7 directories | Script now sets `allow_writing_files=False`; directory not deleted to preserve user-visible state |
| C7 engineered features did not improve controlled PR-AUC | Medium | `c7_feature_ablation_report.json`: original 0.6651 vs C7-all 0.6614 | Added complexity not justified | Prefer simpler representation unless C8 evidence supports otherwise |
| No independent external churn dataset exists in repository | High | Only raw Telco and derived cleaned copy; web search attempt failed HTTP 402 | Cannot claim external generalization | Report independent validation unavailable; use internal robustness only |
| Development set combines train+validation | Medium | C6/C7 scripts use `train ∪ validation` as dev | OOF estimates may be optimistic versus fresh customers | Use nested CV and bootstrap uncertainty; never call it independent |
| Threshold costs are illustrative only | Medium | `c7_threshold_results.json`, C6 threshold docs | Business policy cannot be inferred from data | Present multiple cost scenarios; no invented economics |
| Calibration benefits were mixed | Low | C7 calibration: isotonic ECE down but log-loss up | Do not claim calibrated probabilities | Treat probabilities as uncalibrated unless nested evidence improves Brier/log-loss |
| Production bundle untouched | Informational | Hash comparison before/after C7 and C8 start | Safe rollback remains available | Keep untouched through C8 |

Confirmed defects: C6 metadata incompleteness, C7 duplicate ensemble member, C7 SMOTENC frame error, catboost side-effect directory, negative feature ablation. Potential risks: dev-set optimism, repeated-selection bias, absence of external data, illustrative costs.

## Conclusion

No confirmed target leakage or test-driven selection was found in C6/C7 source order; however, the test set is historically inspected and must remain excluded from C8 decisions. C8 will use development-only repeated CV, nested CV, bootstrap CIs, segment/error analysis, drift/robustness and business threshold scenarios.
