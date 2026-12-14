# C9 Hyperparameter Optimization

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Optuna TPE, seed 42, PR-AUC objective on 5-fold development CV; no test access.

- xgb: trials=40, best PR-AUC=0.6688, params={'learning_rate': 0.12068243367974375, 'n_estimators': 250, 'max_depth': 3, 'subsample': 0.95, 'colsample_bytree': 0.75, 'min_child_weight': 1, 'gamma': 0.8500000000000001, 'reg_alpha': 0.9500000000000001, 'reg_lambda': 6.5}
- lgb: trials=40, best PR-AUC=0.6679, params={'learning_rate': 0.031200655208300985, 'n_estimators': 350, 'num_leaves': 7, 'min_child_samples': 60, 'subsample': 0.65, 'colsample_bytree': 0.95, 'reg_lambda': 4.2}
- cat: trials=40, best PR-AUC=0.6713, params={'learning_rate': 0.0101382524259837, 'iterations': 850, 'depth': 4, 'l2_leaf_reg': 7.5}

No early stopping was used on scoring folds to avoid leakage; estimator counts were searched directly.