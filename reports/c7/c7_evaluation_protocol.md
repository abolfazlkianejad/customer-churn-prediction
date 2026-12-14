# C7 Evaluation Protocol

## Split discipline

The historical split from `artifacts/reports/split_metadata.json` is retained exactly: train 4,930, validation 1,056, test 1,057, stratified seed 42. C7 uses the union of train+validation (5,986 rows) as **development data** for all model selection. The test split is not used for hyperparameter tuning, feature selection, threshold choice, calibration, or winner selection. It remains previously inspected historical evidence, not a fresh holdout.

## Cross-validation

- `RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)` on development data.
- Each fold receives a newly fitted preprocessing pipeline: imputation medians/modes, scaling and one-hot categories are learned from fold-training rows only.
- Oversampling and SMOTENC, where evaluated, are applied only to fold-training rows after preprocessing fit decisions are scoped to that fold.
- OOF probabilities are averaged across the two repeats for each observation and used for threshold, calibration, ensemble and error analysis.
- Fold-level metrics produce mean, standard deviation and 95% t-intervals.

## Metric definitions

- Ranking: ROC-AUC and average precision (PR-AUC) from positive-class probabilities.
- Classification at a stated threshold: accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, confusion matrix.
- Probability quality: Brier score, log loss with clipping to `[1e-12, 1-1e-12]`, and 10-bin expected calibration error `sum_k (n_k/n) |mean(p_k) - mean(y_k)|`.
- All numbers are computed with the same helper for CV, OOF and final historical test confirmation.

## Model selection

Selection uses development OOF results only and considers PR-AUC, ROC-AUC, F1, precision/recall trade-off, calibration, fold stability, inference cost, model size and complexity. No single metric determines the winner. The historical test set is used once, after selection, solely to document whether the chosen candidate reproduces its expected ranking quality.

## Reproducibility

`python -B scripts/c7_experiments.py` with seed 42, fixed folds, fixed Optuna samplers, and full configuration written to `reports/c7/` and the C7 candidate bundle.
