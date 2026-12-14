# SmartPredict ML Evaluation Review

**Date:** 2026-12-05  
**Evidence source:** raw IBM Telco CSV, `configs/data.yaml`, `configs/train.yaml`, `src/smartpredict`, saved artifacts, and independent reproduction; no fabricated metrics; no test-driven model changes

## Verdict

**VERIFIED on this workspace for reproducibility and internal artifact consistency. NOT production-ready without operational validation.** The locked `xgboost` + `0.46` policy reproduces the saved isolated test results exactly. The selected model is not shown to be statistically significantly better than Logistic Regression on validation. No calibration acceptance, causal claim, business-cost validation, or new untouched future evaluation is claimed.

## 1. Dataset verification

Independently using `load_csv`, `DatasetSchema`, `validate_dataset`:

- Source `data/raw/telco_customer_churn.csv`, `utf-8-sig`, comma, 21 raw strings.
- **7,043 rows / 21 columns.**
- SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`, matching `dataset_metadata` and model metadata.
- `customerID` unique; no duplicate IDs; no silent row drop; no silent source repair.
- Target `Churn`, positive `Yes`, negative `No`, exact labels. Total **1,869 positive / 5,174 negative**; prevalence ≈ 0.2653.
- **No blocking validation errors.**
- **11** `TotalCharges` values are single-space blank, all `tenure=0`, all represented as missing numeric, emitted as `BLANK_NUMERIC`, then training-only median imputed.
- No invalid numeric/infinite/unknown-category/duplicate issues found. No target-derived feature; `customerID` not model input.
- Configured ranges: `tenure [0,72]`, `MonthlyCharges [0,150]`, `TotalCharges [0,10000]`, `SeniorCitizen {0,1}`.
- `Churn` optional at inference; 20 raw inference columns including `customerID`, **19 raw model fields**, then **45 transformed features**. Feature order matches saved preprocessor; `remainder=drop`.

## 2. Split integrity

`stratified_split` uses `train_test_split(... shuffle=true, stratify=...)`, seed **42**, ratios **0.70 / 0.15 / 0.15**. Split before fitting any preprocessor.

Independent checks on persisted `split_metadata.json` and processed splits:

- **train 4,930**, positive 1,308 / negative 3,622.
- **validation 1,056**, positive 280 / negative 776.
- **test 1,057**, positive 281 / negative 776.
- Pairwise index overlap train/validation, train/test, validation/test = **0**.
- Union = **7,043**, no duplicate overlap.
- No separate customer-ID grouping beyond unique IDs; no duplicate customer rows found. Real-world future train/serving drift is not guaranteed.

### Sealing status

The final test report and prior audit reports show test metrics have been inspected repeatedly. **The test set is not perfectly sealed historically.** It was not changed, not refitted, and not used by this audit. It remains excluded from training, CV, model selection, threshold, calibration choice, and optimization. Any future model/policy change requiring independent claims needs a **new untouched sealed dataset**, not reuse of this already-inspected test split.

## 3. Preprocessing and leakage

- `fit_transform_features` calls `fit_transform` only on `split.train`, then `transform` on validation/test.
- numeric `SimpleImputer(strategy=median)` then `StandardScaler`.
- categorical `SimpleImputer(strategy=most_frequent)` then `OneHotEncoder(handle_unknown=ignore, sparse_output=false)`.
- Unknown categories at raw inference are rejected by `validate_dataset`; `handle_unknown=ignore` is a second preprocessing safeguard, not a substitute for raw-domain validation.
- `customerID`, `Churn`, and undeclared extras are dropped.
- The **same serialized preprocessor** is saved and used at inference; no `fit`, `fit_transform`, or refitting in `predict_from_raw`.
- `evaluate_model` uses probabilities and explicit threshold, then `evaluate_predictions`; no test refit.
- Optuna uses fold-local preprocessor per `StratifiedKFold`; validation/test not supplied to optimization.
- No formula-derived target, no ID encoding, no target leakage, no processed split produced after fitting preprocessing.

## 4. Model construction and comparison

### XGBoost selected model

- `xgboost.XGBClassifier`.
- `objective=binary:logistic`, `eval_metric=logloss`, `tree_method=hist`.
- `n_estimators=200`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=3`, `reg_lambda=1.0`, `n_jobs=-1`, seed 42.
- `predict_proba`; positive class index found from `model.classes_`, not assumed; output finite `[0,1]`.
- `model.n_features_in_` checked against 45; metadata feature names/count checked against preprocessor.

### Four candidates

Same train/validation records and same fitted preprocessor, no candidate-specific leakage. `evaluation.primary_metric=roc_auc`, `maximize`, deterministic `(score, model_name)`, missing score last, failed models retained. No test comparison; no metric switch. **`optimized_candidate_deployed=false`.**

| Model | Validation ROC-AUC | Validation F1 | Validation recall |
|---|---:|---:|---:|
| XGBoost selected | 0.8458924 | 0.5880077 | 0.5428571 |
| Logistic Regression | 0.8453125 | 0.6182495 | 0.5928571 |
| Decision Tree | 0.8387242 | 0.6137566 | 0.6214286 |
| Random Forest | 0.83832 | 0.5770 | 0.5286 |

Saved `artifacts/reports/model_comparison.json` is source for full metrics; no synthetic results. Independent reconstruction of XGBoost and Logistic Regression on validation returned same AUC values.

### Uncertainty: XGBoost vs Logistic Regression

Same-seed XGBoost plus independently trained-on-train Logistic Regression on identical validation records:

- XGBoost AUC `0.8458923969072164`.
- Logistic Regression AUC `0.8453124999999999`.
- Delta `+0.0005798969072165`.
- **10,000 paired nonparametric bootstrap resamples, seed 42, stratified input order, n=1056, 10000 used.**
- **95% percentile CI `[-0.01014730017298474, +0.010918637043323184]`.**
- CI includes zero. **No statistically significant XGBoost advantage is established.** No metric switch or retuning. A stricter nested-CV/sealed-holdout and possibly pre-specified non-inferiority analysis would be needed for a business claim.

## 5. Cross-validation and Optuna

- `StratifiedKFold`, 5 folds default, shuffle seed 42; binary stratification; no test access.
- Fresh preprocessor per fold; fit only fold-train; score fold-validation; no test fitting.
- Correct `maximize`/`minimize` conversion to Optuna maximization; no failed score treated as success.
- 12 trials default, timeout 900, seeded TPE; `NopPruner` because no `trial.report`; failed trials counted; no silent no-results; `gc_after_trial`; explicit Optuna storage disposal added.
- No unbounded claim of global optimum; no expensive optimization run in this audit.
- `optimized_candidate_deployed=false`; `test_split_evaluated=false`.
- Baseline vs optimized threshold comparison uses **baseline model on validation**, not final-test promotion; separate isolated test only for selected baseline.
- **Selection-bias limitation:** model selection and Optuna/threshold selection both use validation. Optuna optimized candidate is not promoted; baseline final test does not eliminate winner's curse for a future promoted candidate. A new nested CV/sealed holdout is required for unbiased new tuning claims. Existing final test remains previously inspected.

## 6. Decision threshold audit

`optimization.threshold.analyze_thresholds` uses **validation probabilities only**. No test labels. `source_split=validation`.

- Candidate grid `0.05..0.95` step `0.01`, plus **0.5 baseline**; deterministic ordered set.
- Label `probability >= threshold`, not `>`.
- Metrics `precision`, `recall`, `F1`, `accuracy`, `specificity`, `false_positives`, `false_negatives`.
- Configured `criterion=weighted_score`, `weights precision .25`, `recall .50`, `F1 .25`.
- `min_precision=0.60`, `min_recall=0.0`, `min_specificity=0.0`; eligible filtering before max; ineligible cannot win.
- Deterministic max key `(round(score,12), threshold)`.
- If no eligible, **fallback to full validation grid + `fallback_used=true` + warning**; current `fallback_used=false`, `eligible_thresholds=49`.
- If `enabled=false`, baseline .5 retained.
- Hypothetical costs `false_positive=1`, `false_negative=4`, `basis=illustrative_only`; **not measured business economics**; `expected_cost` scenario not evidence.
- `optional expected_cost`; no test-based cost optimization.

### Selected `0.46` vs baseline `0.50` (validation, XGBoost)

| Threshold | Precision | Recall | F1 | Accuracy | Specificity | FP | FN | Selection score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.46 selected | 0.6091954 | 0.5678571 | 0.5878004 | 0.7888258 | 0.8685567 | 99 | 120 | 0.5831775 |
| 0.50 baseline | 0.6413502 | 0.5428571 | 0.5880077 | 0.7982955 | 0.8904639 | 76 | 128 | 0.5787681 |

`0.46` wins only under configured validation objective; it trades lower specificity/accuracy/precision for higher recall, 8 fewer FN, 23 more FP. Not proof of actual business value.

### CLI/API/artifact consistency

- Saved `decision_threshold.selected_threshold=0.46`; `source_split=validation`.
- `final_test.decision_policy.decision_threshold=0.46`; `threshold_changed_after_test_evaluation=false`.
- `read_decision_threshold` reads saved value; `predict_from_raw` uses it; `PredictionResponse.threshold=0.46`; `GET /model/info decision_threshold=0.46`.
- Streamlit uses backend response threshold; no independent rethresholding.
- Training preserves existing `0.46` if no explicit `--decision-threshold`; `python -m smartpredict.cli.optimize` selects validation threshold; no silent `0.5` reversion.
- `artifacts/optimization/threshold_analysis.json` legacy schema `1.0`; model metadata schema `2.0`; reader supports `1.0`/`1.1` threshold reports as implemented; no fabricated migration. No observed disagreement.

## 7. Final test independently reproduced

Loaded approved `load_validated_bundle`, re-split original validated raw data seed 42, dropped only target for inference, `predict_from_raw(threshold=bundle.threshold)`, no fitting. **n=1057, positive=281, TN=687/FP=89/FN=129/TP=152, confusion `[[687,89],[129,152]]`, orientation `[[TN,FP],[FN,TP]]`, positive=1=Churn.** Saved persisted test split also n=1057 positive=281. Same records; same locked model/preprocessor; no refit.

| Metric | Independently reproduced | Saved | Delta |
|---|---:|---:|---:|
| ROC-AUC | 0.8376128150566827 | 0.8376128150566827 | 0 |
| Average precision | 0.6636664290840578 | 0.6636664290840578 | 0 |
| Accuracy | 0.793755912961211 | 0.793755912961211 | 0 |
| Precision | 0.6307053941908713 | 0.6307053941908713 | 0 |
| Recall | 0.5409252669039146 | 0.5409252669039146 | 0 |
| F1 | 0.5823754789272031 | 0.5823754789272031 | 0 |
| Brier score | 0.13749238617848691 | 0.13749238617848691 | 0 |
| Log loss | 0.4237773585430311 | 0.4237773585430311 | 0 |

Positive-class probability extraction and `predict` recalibration to `>=0.46` match. `final_test_report.json` identity, feature contract, fingerprint, threshold, and versions are internally consistent; no stale active report found. `final_test_report.previous.json` retained; no artifact overwritten in audit. `final_report.refresh_final_test_report` preserves backup and rebuilds checksum but **not invoked here**.

## 8. Probability quality and calibration

`evaluate_predictions` computes Brier and log-loss on positive-class `predict_proba`, probability validated `[0,1]`, finite, no silent clipping before metrics. Log loss clips only `1e-12` as safe numerical guard; Brier no probability imputation; `predict_proba` not threshold-dependent. No fabricated probabilities; if unavailable `probabilities=null`, ranking metrics warn/skip. `positive_probabilities` returns null when unavailable or positive class absent. `evaluate_model` non-default threshold then fails if no probabilities.

`calibration_summary` uses 5 equal-width bins on test, no calibrator. Saved `final_test.calibration`:

- Brier `0.13749238617848691`.
- Bins counts `[573,202,150,89,43]`, total 1057.
- `max_absolute_gap=0.037646497233530085`.
- "No calibration model was fitted"; small bins unstable.
- Validation-only baseline `Brier` XGB `.13591197`, LR `.13666693`; `log_loss` XGB `.41745`, LR `.41877`.

### Constant-prevalence baseline

On test `p=281/1057=0.26584673604541154`, constant probability `p`, no fitted model: **Brier = p(1-p)=0.19517224897941282**, **log-loss = -[p ln p+(1-p)ln(1-p)]=0.579084008817295**, AUC=.5, average precision=p. Saved model Brier `.13749` and log loss `.42378` are better than this constant test-prevalence baseline. On validation `p=280/1056=0.26515151515151514`, constant Brier `0.19484618916437096`, log loss `0.5783765660185102`. This diagnostic baseline uses evaluation-set prevalence; it is not a fitted SmartPredict policy and is not used to change model or threshold. ROC-AUC/AP baseline not a substitute for calibration.

### Calibration conclusion

`predict_proba` does **not** imply calibrated probability. Existing diagnostics show not perfect reliability; no assertion acceptable calibration. No calibration model implemented. Future calibration: choose method on train + separate validation/CV, use training-only `sklearn.calibration.CalibratedClassifierCV`, keep calibrator + preprocessor + threshold + final artifact pipeline, re-evaluate locked test untouched; no test-fit; add training-serving consistency tests. Recompute `0.46` only on appropriate validation procedure if policy explicitly changed; not in this audit. **No MVP calibration claim.**

## 9. Artifact integrity and serialization

- `ARTIFACT_METADATA_SCHEMA_VERSION=2.0`, bundle `2.0`, supported `1.0`/`2.0`.
- Required `best_model`, `preprocessor`, `metadata`, `comparison`, `final_test`.
- Runtime exact `numpy/pandas/scikit-learn/joblib/xgboost`, Python major/minor; current artifact `Python 3.13.4`, runtime `3.13`.
- Saved 45 names order, selected model, `classes_`, `n_features_in_`, threshold, features.
- `joblib.dump`, SHA-256 `artifact_integrity`, compare, reject missing/corrupt/unrecorded/disagreement; `load_validated_bundle` single `joblib.load` boundary after checks.
- No outside `src` production `joblib.load`; test-only direct roundtrips.
- **Integrity, not authenticity:** checksums not signature/provenance; an attacker rewriting both bundle + metadata can create consistent malicious bundle. Trusted read-only artifacts + external signing/attestation + trust root required. No authenticity claim.
- Fresh process + fresh isolated core wheel import tested; artifact-compatible pinned runtime still required. No Docker run.

## 10. SHAP explainability

CLI `python -m smartpredict.cli.explain`, no retraining/refit; saved bundle + validation raw. `shap.TreeExplainer`, `shap_tree`, transformed 45 features, same preprocessor. Global mean abs SHAP, 100 sampled validation rows, base value; local 3 records + 45 contributions + probability + label + plots; `output_directory`, `overwrite`. Validation only, test not used. No new FastAPI SHAP route; no dashboard SHAP in this scope. SHAP not causality, not a calibration metric, not production-readiness proof. Top features are model-dependent. Existing local artifacts absolute paths; no public serving.

## 11. Model/data limitations

Small Telco reference dataset; `customerID` no features; no temporal holdout or customer-group CV; no drift/fairness/privacy evaluation; no business cost evidence; no calibration acceptance; no external validation; no model versioning/monitoring rollback; no statistical superiority; no new test; no real-time outcome feedback; no claim fairness/legal/compliance/production reliability. `model_metadata` `trained_at`, seed, params, fingerprint, sizes, versions are audit fields, not guarantees.

## Component status

- Data ingestion/validation/splitting: **VERIFIED** on supplied real dataset.
- Training-only preprocessing/no leakage: **VERIFIED** source + tests + independent checks.
- Model comparison policy: **VERIFIED** source + artifacts + reconstruction; statistical superiority **NOT VERIFIED**.
- CV/Optuna no test leakage: **VERIFIED** source + tests; no new optimization run.
- Threshold `.46` policy consistency: **VERIFIED** source + artifacts + API + dashboard.
- Final test reproduction: **VERIFIED** exact numerical reproduction on current artifacts.
- Calibration acceptance: **NOT VERIFIED**; no calibrator.
- Future unseen-data performance/production reliability: **NOT VERIFIED**.
