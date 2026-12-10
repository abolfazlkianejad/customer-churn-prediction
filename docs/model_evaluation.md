# Model Evaluation

## Scope and honesty

Source-checked against `artifacts/models/model_metadata.json`, `artifacts/reports/final_test_report.json`, `artifacts/reports/model_comparison.json`, `artifacts/reports/split_metadata.json`, `artifacts/reports/validation_report.json`, `artifacts/optimization/threshold_analysis.json`, `configs/train.yaml`, source code, and existing `reports/production_readiness/ml_evaluation_review.md`. No model was retrained, no artifact changed, no threshold tuned, no test-driven edit, no new test set created, no calibrator fitted, no metric invented. The following are saved results, not fresh performance guarantees.

**Demonstration/portfolio status, not validated commercial production.** Existing independent reproduction evidence is retained in `ml_evaluation_review.md`; this documentation phase itself does not claim a new statistical experiment.

## Dataset

- **IBM Telco Customer Churn**, supplied `data/raw/telco_customer_churn.csv`, UTF-8-sig, comma, `Churn` `Yes`/`No`.
- **7,043 rows / 21 columns**, target `Churn`, positive `Yes`, negative `No`, `customerID`, 19 raw model fields, `customerID` + target inference totals 20/21.
- **1,869 positive / 5,174 negative**, prevalence `0.2653`; source fingerprint SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- no blocking validation errors, duplicate IDs, invalid infinite numeric, unknown category, or silently dropped source rows in supplied data.
- 11 `TotalCharges` blank values with `tenure=0`, reported `BLANK_NUMERIC`, numeric missing, train-median imputation. No raw unknown imputation at inference.
- `customerID` no model feature, `Churn` no target-derived feature. Unknown inference category rejected; `handle_unknown=ignore` secondary.
- numeric `SeniorCitizen,tenure,MonthlyCharges,TotalCharges`; categorical rest; ranges/categories in `configs/data.yaml`.
- **45 transformed features**. Order matches preprocessor. `remainder=drop`.
- numeric median + `StandardScaler`; categorical most-frequent + `OneHotEncoder`; fitted only train; same serialized preprocessor inference.

## Split and leakage

- `train_test_split(shuffle=True, stratify=Churn, random_state=42)`, ratios **0.70 / 0.15 / 0.15** before fitting.
- **train 4,930** (1,308 positive / 3,622 negative)
- **validation 1,056** (280 / 776)
- **test 1,057** (281 / 776)
- union 7,043; pairwise index overlap 0; no duplicate IDs found; same records checked persisted/raw.
- no `fit`/`fit_transform` in inference; preprocessing train-only; CV fold-local preprocessor; no test optimization.
- no separate customer grouping beyond unique IDs; no temporal holdout; future drift not guaranteed.

### Test-set honesty

`final_test_report.json` says no threshold/model selection used test labels and no threshold changed after test. But existing `ml_evaluation_review.md` notes test metrics have been inspected repeatedly. **Current final test is not perfectly sealed historically.** It remains excluded from training/CV/selection/threshold/calibration/optimization. No test tuning in this task. Future independent claims require new untouched external data, not repeated use of this test. `final_test_report.previous.json` preserved. No claim of new sealed test.

## Candidate comparison

Actual `artifacts/reports/model_comparison.json`, selection split validation, primary `roc_auc`, maximize, deterministic tie/missing ordering, no test metrics, no fabricated outputs, no synthetic results, no `optimized_candidate_deployed`. Four candidates on same train/validation/preprocessing:

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost selected** | **0.8458923969** | 0.7982954545 | 0.6413502110 | 0.5428571429 | 0.5880077370 | 0.1359119720 | 0.4174514552 |
| Logistic Regression | 0.8453125000 | 0.8058712121 | 0.6459143969 | 0.5928571429 | **0.6182495345** | 0.1366669279 | 0.4187733536 |
| Decision Tree | 0.8387242268 | 0.7926136364 | 0.6062717770 | 0.6214285714 | 0.6137566138 | 0.1395077825 | 0.4243676264 |
| Random Forest | 0.8383215206 | 0.7945075758 | 0.6351931330 | 0.5285714286 | 0.5769980507 | 0.1383399453 | 0.4263753251 |

Full unrounded metrics always remain in source. `primary_score=roc_auc`. XGBoost selected; Logistic Regression remains competitive. **No statistical XGBoost advantage.**

### Paired uncertainty

Existing `ml_evaluation_review.md`, 10,000 paired nonparametric bootstrap resamples seed42 n1056, validation:

- XGB `0.8458923969072164`; LR `0.8453124999999999`; delta `+0.0005798969072165`
- 95% percentile CI **`[-0.01014730017298474, +0.010918637043323184]`**
- includes zero; no significance; no metric switch/retune; no nested-CV/new sealed production claim.
- both independently trained only on train in that audit; no test comparison.

## Cross-validation and Optuna

- `StratifiedKFold`, 5, shuffle seed42; train-only; fresh preprocessor; no test.
- XGBoost default 12 trials timeout900 seed42 TPE; maximize ROC-AUC; `NopPruner` because no `trial.report`; 5-fold metrics; failed trials counted; no no-result success; no global optimum; `optimized_candidate_deployed=false`.
- optional Optuna does not overwrite current locked artifact by itself; no current optimization run in this phase. **Optuna 5.1.0 pinned for development**, no FastAPI runtime requirement.
- explicit `close_optuna_storage`, `StudyResult.close` idempotent, `run_optimization` full-body cleanup, `run_optimization_pipeline try/finally`, no double close, no premature close, no `ResourceWarning` observed. No warning suppression.
- selection bias: model and threshold both use validation; final test doesn't prove new optimized candidate; `optimized_candidate_deployed=false`. Existing test not re-sealed.

## Locked decision policy

Saved `decision_threshold=.46`, `final_test.decision_policy.threshold_selection_split=validation`, `source_split=validation`, `threshold_changed_after_test_evaluation=false`, `PredictionResponse.threshold=.46`, `/model/info=.46`. No `0.5` silent reversion. **`label = churn_probability >= 0.46`.** No dashboard rethreshold. No artifact change. No production/business optimum.

### Validation selection

`analyze_thresholds`, validation probabilities only, no test labels, `.05` to `.95` step`.01`, plus `.50`; `criterion=weighted_score`, precision `.25`, recall `.50`, F1 `.25`; `min_precision=.60`, `min_recall=0`, `min_specificity=0`; deterministic `(round(score,12),threshold)`; eligibility before max; no eligible fallback full grid + warning; disabled baseline `.5`. `fallback_used=false`, `eligible_thresholds=49`. No measured business costs; illustrative FP1/FN4 `expected_cost` scenario optional. No test cost optimization.

| Validation threshold | Precision | Recall | F1 | Accuracy | Specificity | FP | FN | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **.46** | .6091954 | .5678571 | .5878004 | .7888258 | .8685567 | 102 | 121 | **.5831775** |
| .50 | .6413502 | .5428571 | .5880077 | .7982955 | .8904639 | 85 | 128 | .5787681 |

`.46` higher recall/**7 fewer FN** vs `.50` (FN 121 vs 128), but **17 more FP** (FP 102 vs 85) and lower specificity/accuracy/precision. Derived from validation support (776 negatives, 280 positives) and the saved `threshold_analysis.json` rates; TP/TN are 159/674 at `.46` and 152/691 at `.50`. Not actual business value.

## Final test evidence (not re-run for documentation)

Locked XGBoost + `.46`, no fitting, **n=1057**, positive `Churn=Yes=1` `281`, negative `776`.

| Metric | Saved / source | Precision |
|---|---:|---|
| **ROC-AUC** | **0.8376128150566827** | threshold-independent |
| **Average Precision** | **0.6636664290840578** | threshold-independent |
| **Accuracy** | **0.793755912961211** | at `.46` |
| **Precision** | **0.6307053941908713** | `TP/(TP+FP)`, Churn=Yes |
| **Recall** | **0.5409252669039146** | `TP/(TP+FN)`, Churn=Yes |
| **F1** | **0.5823754789272031** | `2PR/(P+R)`, Churn=Yes |
| **Brier Score** | **0.13749238617848691** | probability, lower better |
| **Log Loss** | **0.4237773585430311** | probability, lower better; numerical clip `1e-12` safe guard |

`metric_groups` distinguishes threshold-dependent/independent. `final_test.metrics` duplicate full list. Rounded README not source. **Confusion `[[TN,FP],[FN,TP]]=[[687,89],[129,152]]`.** TN687 FP89 FN129 TP152. Negative support776 positive281 total1057. No probability unavailable; `warnings=[]`. No `probabilities=null` output claim. No fabricated output.

Existing independent reproduction exact zero delta for all metrics, no artifact changes. Constant-prevalence baseline `p=.26584673604541154`, Brier `.19517224897941282`, logloss `.579084008817295`, AUC.5/AP=p; model better in saved output but not calibration claim.

## Probability quality / calibration

`predict_proba`, positive class from `model.classes_`, finite `[0,1]`, no silent probability imputation, no threshold applied before probability metrics. Brier + logloss retained. **Calibration diagnostics are descriptive, not calibration acceptance.** Saved five equal-width bins counts `[573,202,150,89,43]`, `max_absolute_gap=.037646497233530085`, small bins unstable. No calibration model fitted. No assertion that `P=.46` is true churn rate or that operational `.46` is calibrated decision rule. **Calibration: NOT VERIFIED.** Future calibration needs train + separate validation/CV, frozen evaluation, no test-fit, versioned calibrator/artifact, `.46` policy reevaluation only if explicitly authorized.

## Explainability

`python -m smartpredict.cli.explain`, saved bundle, no retrain, `shap.TreeExplainer`, `shap_tree`, 45 transformed names, same preprocessing, max100 background, sample100, local3, outputs global mean absolute SHAP + local + plots. No public FastAPI SHAP route, no dashboard SHAP, no causality/calibration/fairness/production proof. Existing `artifacts/explainability/` unchanged. `docs/dashboard.md` does not invent explanation pages.

## Artifact integrity and limitations

`model_metadata.schema_version=2.0`, `artifact_bundle_schema_version=2.0`, supported `1.0/2.0`, safe artifact paths, joblib, metadata, feature/class/version/threshold checks, SHA256, trusted read-only artifacts. **Integrity not authenticity/provenance**, no signed model, no external trust root. Fresh source artifacts required. No model versioning/registry/rollback claim.

**Model limitations:** small historical dataset; no external validation; no temporal/group split; no real outcomes feedback; no drift/fairness/privacy/commercial review; no business-cost truth; no calibration; no significant XGBoost advantage; no future-performance guarantee; no causal/treatment; no automated sole decision; no production readiness. No `Churn` target training feature. `customerID` not feature. `0.46` not universal. `n=1057` test result not production SLA. See [architecture](architecture.md), [security audit](../reports/production_readiness/final_security_audit.md), and [operational verification](../reports/production_readiness/final_operational_verification.md).
