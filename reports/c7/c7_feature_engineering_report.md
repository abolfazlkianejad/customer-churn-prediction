# C7 Feature Engineering and Feature Selection

C7 added eight target-independent interaction features to the C6 representation: `month_to_month_electronic`, `tenure_per_contract_year`, `monthly_per_service`, `service_per_tenure`, `no_security_support`, `fiber_electronic`, `senior_month_to_month`, `high_monthly_new`. All are row-wise; imputation, scaling and encoding remain fold-local in `C7Preprocessor`. `customerID` and `Churn` are excluded.

## Ablation (XGBoost Optuna params, 5-fold OOF on development)

| Feature set | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| original features only | 0.8495 | **0.6651** | 0.5871 |
| C6 engineered features | 0.8487 | 0.6637 | 0.5904 |
| C6 + C7 interactions | 0.8490 | 0.6614 | 0.5913 |
| C7 interactions only added to base | 0.8490 | 0.6616 | 0.5838 |
| C7 all with collapsed no-internet categories | 0.8490 | 0.6614 | 0.5913 |

**Conclusion:** C7 interactions did not improve PR-AUC or ROC-AUC over the original representation; differences are within fold variability. The selected Optuna model was trained on all C7 features because the optimization study used that representation, but this is not justified by the ablation. A simpler original-feature model is preferable for deployment unless later evidence supports added complexity.

## Selection evidence

Permutation importance on a 25% development holdout ranked `service_per_tenure` (0.0611), `contract_rank` (0.0600), `InternetService_Fiber optic` (0.0128), `MonthlyCharges` (0.0121), `no_security_support` (0.0107) and `avg_charge_per_tenure` (0.0084) highest. Importance is model-behaviour evidence, not causality, and was not used alone to remove features. Mutual-information/RFE were not executed; no feature was retained solely because of one importance score.
