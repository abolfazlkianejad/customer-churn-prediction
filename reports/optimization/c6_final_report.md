# C6 Advanced Model Optimization — Final Report

Dataset fingerprint: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows: 5986; test rows: 1057 (historically inspected).

## Baseline versus C6 candidate (single final test confirmation)

| Metric | Baseline | C6 candidate | Change |
|---|---:|---:|---:|
| roc_auc | 0.837613 | 0.844554 | +0.69 pp |
| pr_auc | 0.663666 | 0.674406 | n/a |
| accuracy | 0.793756 | 0.788079 | -0.57 pp |
| precision | 0.630705 | 0.582609 | -4.81 pp |
| recall | 0.540925 | 0.715302 | +17.44 pp |
| f1 | 0.582375 | 0.642173 | +5.98 pp |
| brier | 0.137492 | 0.135413 | -0.21 pp |
| log_loss | 0.423777 | 0.416659 | -0.71 pp |

- Selected threshold: 0.33 (OOF development F1 rule); baseline threshold 0.46.
- Cross-validation ROC-AUC: {'mean': 0.8498866950194802, 'std': 0.010299123070177727, 'ci_low': 0.8425191462057868, 'ci_high': 0.8572542438331736}
- Cross-validation PR-AUC: {'mean': 0.6692365483849001, 'std': 0.02352114231484818, 'ci_low': 0.6524105367936546, 'ci_high': 0.6860625599761456}
- Selected candidate source: optimized_xgboost.
- Aspirational 85% precision/recall/F1 and ROC-AUC >= 0.90 are assessed against the final table; no target value was fabricated.
- Test set was used once for confirmation after selection; it remains previously inspected, not a newly untouched holdout.
- No statistically significant superiority is claimed; fold confidence intervals are reported in c6_cross_validation_report.json.
- LightGBM, CatBoost, imbalanced-learn and EBM were unavailable and were not installed; SMOTE/ SMOTENC was not executed.
- Plots and all supporting JSON reports are in `reports/optimization/`.

## Additional evidence

- **Confusion matrix (candidate, test):** `[[TN 632, FP 144], [FN 80, TP 201]]`; baseline was `[[687, 89], [129, 152]]`. The candidate identifies 49 more churners (TP 201 vs 152) at the cost of 55 more false positives.
- **Selected threshold:** 0.33, chosen by maximum out-of-fold F1 on development predictions. This is a statistical policy, not a measured business optimum.
- **Training duration:** 2.87 s for the final XGBoost fit on 5,986 development rows with the Optuna-selected configuration.
- **Inference latency:** ~0.0035 ms per row (200-row batch mean 0.000703 s, local CPU).
- **Model size:** `best_model.joblib` 286,191 bytes; `preprocessing_pipeline.joblib` 9,444 bytes.
- **Dataset fingerprint:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- **Selected features:** 66 transformed columns (4 base numeric + 16 engineered numeric + 15 base categorical one-hot + tenure-group one-hot), fully listed in `c6_final_comparison.json`.
- **Reproducibility:** Python 3.13.4; `python -B scripts/c6_experiments.py`; seed 42; repeated stratified 5x2 CV; saved Optuna SQLite study `c6_optuna_study.db`; all folds use fold-local preprocessing and resampling.

## Target assessment

| Target | Achieved? | Evidence |
|---|---|---|
| Accuracy >= 0.85 | No | 0.7881 |
| Precision >= 0.85 | No | 0.5826 |
| Recall >= 0.85 | No | 0.7153 |
| F1 >= 0.85 | No | 0.6422 |
| ROC-AUC >= 0.90 | No | 0.8446 |

## Regressions and deployment decision

Precision (-4.81 pp) and accuracy (-0.57 pp) regressed; recall (+17.44 pp), F1 (+5.98 pp), ROC-AUC (+0.69 pp), PR-AUC (+1.07 pp), Brier and log loss improved. The candidate is **not cleared for production replacement**: it shifts the precision/recall balance substantially and the test set was previously inspected. A versioned, integrity-checked bundle is available at `reports/optimization/c6_bundle/` for review only; the production bundle was not modified.

## Negative and unavailable experiments

- Feature engineering did not improve PR-AUC: baseline features 0.6679 vs all engineered 0.6668 (see `c6_feature_engineering_report.md`).
- No ensemble beat the strongest single model: stacking PR-AUC 0.6658 vs 0.6668.
- Calibration did not improve Brier/log loss; isotonic reduced ECE (0.0065 vs 0.0149) but worsened log loss.
- Oversampling and class weighting raised recall to ~0.77-0.80 with precision ~0.52-0.54; useful only under a recall-first policy.
- LightGBM, CatBoost, imbalanced-learn (SMOTE/SMOTENC) and EBM were unavailable and were not installed; no results are claimed for them.
