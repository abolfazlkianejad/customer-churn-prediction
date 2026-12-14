# C7 — Advanced Model Benchmarking & Reliability Engineering — Final Report

## 1. Executive summary

C7 executed a full read-only-audited, evidence-driven improvement program on the IBM Telco dataset using the unchanged historical split. All model selection, thresholding, calibration and feature decisions used development data only; the historical test split was used once for confirmation and is explicitly not a fresh holdout. The selected candidate is a tuned XGBoost trained with the C7 feature representation at threshold 0.37. It improves ranking (ROC-AUC 0.8470, PR-AUC 0.6774) and calibration/log-loss over the production baseline and C6, but precision remains below production and recall/F1 remain below C6. No aspirational 85% target was achieved. The candidate is packaged separately and is **not deployed**.

## 2. Repository audit

Verified branch `main`, HEAD `8c959bdd...`, pre-existing user changes preserved (`pyproject.toml`, `requirements.txt`, untracked `.github/`, `reports/deployment/`, `reports/production_readiness/`, C6 files). Production artifacts unchanged (SHA prefixes `92B3F6D6975A`, `56166A0A2AC2`). See `c7_initial_audit.md`.

## 3. C6 verification

C6 test metrics were reproduced from its saved bundle: ROC-AUC 0.844554, PR-AUC 0.674406, F1 0.642173, confusion `[[632,144],[80,201]]`, threshold 0.33 (Brier/log-loss ~1e-8 path differences). OOF F1 0.5881 in the C6 summary was at threshold 0.5; at selected threshold 0.33 OOF F1 was 0.6417, matching test F1 0.6422. Threshold selection order, OOF generation, Optuna objective, calibration and stacking were verified in source. Defect found: C6 bundle metadata did not record feature-group/preprocessing flags; C7 bundle fixes this.

## 4. Data quality

7,043x21, 1,869 churn (26.54%), 11 blank `TotalCharges` all with `tenure=0`, 0 duplicate rows/IDs, 73 duplicate feature vectors, 18 conflicting-label groups. No rows removed. See `c7_data_quality_report.md`.

## 5. Evaluation methodology

Repeated 5x2 stratified CV on 5,986 development rows, fold-local preprocessing and resampling, OOF probability averaging, t-intervals, consistent metric definitions. See `c7_evaluation_protocol.md`.

## 6. Models benchmarked

Logistic Regression, Ridge Classifier, Linear SVM, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, LightGBM, CatBoost (OHE and native categorical), RBF SVM. Top OOF PR-AUC: Logistic 0.6630, tuned XGBoost 0.6620, Linear SVM 0.6600. CatBoost native was slow (253 s) and not superior. See `c7_model_benchmark.md`.

## 7. Hyperparameter optimization

20-trial Optuna study for XGBoost only (other boosters were below the top-five benchmark cutoff). Objective OOF PR-AUC, best 0.6614. Best params: learning_rate 0.01724, n_estimators 200, max_depth 4, subsample 0.8, colsample_bytree 0.75, min_child_weight 3, reg_lambda 5.0. See `c7_optimization_report.md`.

## 8. Feature engineering

C7 interactions did not improve PR-AUC (original 0.6651 vs C7-all 0.6614). No feature group retained on performance grounds; the selected model was trained on all C7 features because the Optuna representation used them, which the ablation does not justify. See `c7_feature_engineering_report.md`.

## 9. Class imbalance

Class weighting and random over/under sampling raised recall to ~0.78-0.80 but precision fell to ~0.52. SMOTENC worked after a fold-frame fix but reduced PR-AUC (0.6395 logistic). No strategy adopted. See `c7_imbalance_report.md`.

## 10. Threshold analysis

OOF-selected threshold 0.37 (maximum F1): precision 0.6023, recall 0.6801, F1 0.6389, balanced accuracy 0.7590, MCC 0.4992. Moving from C6's 0.33 raises precision ~3.2 pp and lowers recall ~5.4 pp. No measured business costs; cost scenario illustrative only. See `c7_threshold_report.md`.

## 11. Calibration

Uncalibrated Brier 0.1338 / log-loss 0.4135 / ECE 0.0203. Isotonic reduced ECE to 0.0114 but worsened log-loss to 0.4284; Platt worsened both. No calibrator retained. See `c7_calibration_report.md`.

## 12. Ensembles

Unique-member soft/weighted averaging slightly improved ROC-AUC (0.8489) and PR-AUC (0.6656) but reduced F1 and precision. Stacking improved precision but hurt F1/recall. No ensemble retained. An earlier duplicate-member defect was corrected. See `c7_ensemble_report.md`.

## 13. Model selection

Selected tuned XGBoost on development OOF because it balances ROC-AUC, Brier, production compatibility and stability; not because of the test split. See `c7_model_selection_report.md`.

## 14. Error analysis

OOF false positives 713, false negatives 508, high-confidence errors 81. Month-to-month contracts (n=3,303, churn rate 0.427) and tenure 0-6 (n=1,252, rate 0.527) are the hardest high-volume segments. Electronic check churn rate 0.451. See `c7_error_analysis.md`.

## 15. Explainability

SHAP TreeExplainer on a 200-row development holdout (`plots/c7_shap.png`). Top permutation importances: `service_per_tenure` 0.0611, `contract_rank` 0.0600, fiber-optic indicator 0.0128, MonthlyCharges 0.0121. Descriptive only; no causal claim. See `c7_explainability_report.md`.

## 16. Production compatibility

Bundle at `artifacts/c7/candidate_bundle/` loaded through `load_validated_bundle`; `predict_from_raw` and FastAPI health/prediction returned 200 with threshold 0.37. Full configuration recorded. Production bundle untouched. See `c7_production_readiness.md`.

## 17. Test results

- C7 feature tests: 5 passed.
- Full suite: **334 passed, 5 warnings** (pytest/anyio CallSpec2, Starlette httpx2, Optuna experimental/user warnings).
- Ruff on new C7 files: **All checks passed** after formatting and docstring/import fixes.
- Python compile checks: passed.

## 18. Limitations

Historical test previously inspected; no external cohort; EBM not installed; SMOTENC and C7 interactions hurt PR-AUC; no significance claim; no drift monitoring or artifact signing; CatBoost created an untracked `catboost_info/` directory during earlier runs (future runs prevented with `allow_writing_files=False`); per-model inference latency and size were not measured.

## 19. Reproducibility

```powershell
.\.venv\Scripts\python.exe -B scripts/c7_experiments.py
```
Python 3.13.4, seed 42, 5x2 repeated stratified CV, Optuna TPE seed 42, 20 trials. Optional packages installed into `.venv` only: lightgbm 4.7.0, catboost 1.2.10, imbalanced-learn 0.14.2. Dependency manifests unchanged.

## 20. Final comparison and recommendation

| Metric | Production | C6 candidate | C7 candidate |
|---|---:|---:|---:|
| Accuracy | 0.793756 | 0.788079 | **0.794702** |
| Precision | **0.630705** | 0.582609 | 0.608844 |
| Recall | 0.540925 | **0.715302** | 0.637011 |
| F1 | 0.582375 | **0.642173** | 0.622609 |
| ROC-AUC | 0.837613 | 0.844554 | **0.847007** |
| PR-AUC | 0.663666 | 0.674406 | **0.677418** |
| Brier | 0.137492 | **0.135413** | 0.134811 |
| Log loss | 0.423777 | 0.416659 | **0.414897** |

All table values are **historical test** results, not CV or external independent results. C7 improves over production on seven of eight metrics but precision regresses; C7 improves over C6 on accuracy, precision, ranking and log-loss but recall and F1 regress. ROC-AUC 0.8470 is below the 0.85 target, and all 85% classification targets are unmet.

**Recommendation:** retain the current production model unless a business policy explicitly prefers C7's higher precision/ranking over C6's higher recall/F1. Do not deploy automatically. Obtain a fresh customer cohort before any stronger claim. No commit, push, or production artifact modification was performed.
