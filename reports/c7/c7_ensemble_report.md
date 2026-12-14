# C7 Ensemble Report

Base OOF predictions were generated with identical folds for Logistic Regression, Linear SVM and tuned XGBoost. An earlier run accidentally duplicated XGBoost as a base member; that was corrected and the results below use unique members only.

| Method | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Best single (tuned XGBoost) | 0.8485 | 0.6620 | 0.6389 | 0.6023 | 0.6801 |
| Soft voting | 0.8489 | 0.6656 | 0.6363 | 0.5754 | 0.7116 |
| Weighted average | 0.8489 | 0.6656 | 0.6366 | 0.5759 | 0.7116 |
| Logistic stacking | 0.8487 | 0.6645 | 0.6316 | 0.6207 | 0.6429 |

Soft/weighted averaging slightly improved ROC-AUC (+0.0004) and PR-AUC (+0.0036) but reduced F1 by ~0.0023 and precision by ~2.6 pp. Stacking improved precision but reduced F1 and recall. The meta-model was trained on OOF base predictions with 5-fold meta-CV, not on in-sample predictions.

**Decision:** no ensemble was retained. The gains are small, unstable across metrics, and add inference complexity.
