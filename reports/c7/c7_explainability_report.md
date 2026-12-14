# C7 Explainability Report

SHAP `TreeExplainer` was applied to the selected tuned XGBoost on a 200-row development holdout transformed by the saved C7 preprocessor. Plot: `reports/c7/plots/c7_shap.png`. SHAP values describe model attribution, not causal effects.

Permutation importance on the same holdout (scoring PR-AUC) is saved in `reports/c7/c7_feature_importance.json` and plotted in `reports/c7/plots/c7_feature_importance.png`. Top features:

| Feature | Mean importance |
|---|---:|
| service_per_tenure | 0.0611 |
| contract_rank | 0.0600 |
| InternetService_Fiber optic | 0.0128 |
| MonthlyCharges | 0.0121 |
| no_security_support | 0.0107 |
| avg_charge_per_tenure | 0.0084 |
| fiber_no_support | 0.0056 |

The model relies heavily on tenure/service density and contract structure, which is consistent with churn domain knowledge. `service_per_tenure` is an engineered ratio; its high importance did not translate into a controlled ablation gain, so importance is treated as descriptive. No claim of fairness, causality or business treatment effect is made.
