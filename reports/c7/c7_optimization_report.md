# C7 Hyperparameter Optimization

Optuna was applied only to algorithms that were competitive in the initial benchmark: XGBoost, LightGBM and CatBoost were checked against the top-five PR-AUC ranking; only XGBoost qualified at that stage, so a single study was executed. LightGBM and CatBoost were not tuned because their benchmark PR-AUC was below the top-five cutoff; this avoided wasting computation on clearly inferior candidates under this protocol.

- Study: `c7_xgboost`, 20 trials, seed 42, TPE with 8 startup trials, NopPruner.
- Objective: OOF PR-AUC from 5-fold CV on development data only. No test labels were accessed.
- Best value: **0.6614**.
- Persistent study: `reports/c7/optuna/c7_xgboost.db`; history plot: `reports/c7/plots/c7_optuna_xgboost.png`.

Best parameters:

```json
{
  "learning_rate": 0.017240892195821537,
  "n_estimators": 200,
  "max_depth": 4,
  "subsample": 0.8,
  "colsample_bytree": 0.75,
  "min_child_weight": 3,
  "reg_lambda": 5.0
}
```

The optimized configuration was re-evaluated with the full 5x2 protocol: ROC-AUC 0.8485, PR-AUC 0.6620, F1 0.5844, precision 0.6786, recall 0.5132, Brier 0.1338, log loss 0.4135. Optimization improved PR-AUC only marginally over default XGBoost (0.6594 → 0.6620) and reduced recall at the 0.5 reporting threshold. No claim of a statistically significant improvement is made; fold intervals overlap.
