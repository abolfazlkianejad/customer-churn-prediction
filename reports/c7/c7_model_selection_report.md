# C7 Model Selection Report

Selection used development OOF results only. Historical test results are shown afterwards as previously observed evidence and did not influence the winner.

## Development evidence

| Candidate | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier | Stability |
|---|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.8474 | **0.6630** | 0.5914 | 0.6675 | 0.5309 | 0.1341 | std ROC ~0.01 |
| XGBoost Optuna | **0.8485** | 0.6620 | 0.5844 | 0.6786 | 0.5132 | **0.1338** | std PR ~0.02 |
| Linear SVM | 0.8454 | 0.6600 | 0.5801 | 0.6871 | 0.5019 | 0.1642 | uncalibrated scores |
| Best ensemble | 0.8489 | 0.6656 | 0.6363 | 0.5754 | 0.7116 | not improved | added complexity |

Logistic Regression had the best OOF PR-AUC and competitive calibration; tuned XGBoost had the best ROC-AUC and Brier and is the production-compatible family already used by the project. Ensembles improved ranking marginally but reduced precision/F1 and were rejected. No candidate showed a statistically significant superiority; fold confidence intervals overlap.

## Selected candidate

Tuned XGBoost (`c7_xgboost` Optuna params), C7 all-feature representation, threshold 0.37 selected by OOF F1. It was selected because it best balances ranking quality, calibration, production compatibility and stability, not because of a single test score.

## Historical test comparison (not a selection criterion)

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

C7 improves on production in accuracy, recall, F1, ROC-AUC, PR-AUC, Brier and log loss, but precision is lower than production. It does **not** dominate C6: recall/F1 are lower, while precision/accuracy/ranking are higher. If the business prioritizes recall, C6 remains preferable; if balanced precision/ranking/calibration is preferred, C7 is defensible. No automatic deployment is recommended.
