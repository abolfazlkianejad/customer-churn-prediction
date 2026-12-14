# C6 Feature Engineering Report

## Scope

Engineered features were added as target-independent row-wise transformations in `src/smartpredict/c6_features.py`. No fitted statistic is learned in the feature function; imputation, scaling and one-hot encoding remain inside the fold-local preprocessing wrapper. The raw API input schema is unchanged; `customerID` and `Churn` are never model inputs.

## Rationale by group

| Group | Features | Rationale |
|---|---|---|
| lifecycle | `new_customer`, `long_tenure`, `tenure_years`, `tenure_group` | Churn risk is strongly tenure-dependent; explicit lifecycle indicators help tree models isolate early-life risk. |
| financial | `total_charges_filled`, `avg_charge_per_tenure`, `charge_residual` | `TotalCharges` is approximately `tenure * MonthlyCharges`; a per-tenure average and residual expose billing inconsistency and long-term value. Blank `TotalCharges` with `tenure=0` is set to zero. |
| contract | `contract_rank`, `contract_tenure`, `paperless_electronic` | Contract length is ordinal; tenure-by-contract captures commitment. Electronic-check plus paperless billing is a known high-risk payment combination. |
| service | `n_services`, `security_support_count`, `streaming_count`, `fiber_no_support`, `internet_no_security` | Service depth and missing protective services are plausible churn signals; fiber without support is a known risk segment. |
| profile | `household_count`, `senior_household` | Household structure may modify churn susceptibility for senior customers. |

## Controlled ablation

Protocol: XGBoost with Optuna-selected parameters, repeated 5x2 stratified CV on the same development rows, fold-local preprocessing. Metrics are out-of-fold means averaged across repeats.

| Feature set | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| service | 0.8502 | 0.6680 | 0.5863 |
| profile | 0.8501 | 0.6679 | 0.5891 |
| baseline only | 0.8500 | 0.6679 | 0.5890 |
| lifecycle | 0.8499 | 0.6673 | 0.5908 |
| contract | 0.8498 | 0.6670 | 0.5861 |
| all engineered | 0.8497 | 0.6668 | 0.5894 |
| financial | 0.8499 | 0.6662 | 0.5857 |

**Finding:** no engineered group improved PR-AUC over the baseline feature set under this protocol. Differences are within fold variability (PR-AUC CV std ≈ 0.024). Feature engineering did not provide a measurable performance gain on this dataset and should not be adopted solely on complexity grounds.

## Importance evidence

Permutation importance on a development holdout (never the test split) ranked `tenure` (0.0384), `contract_rank` (0.0312), `avg_charge_per_tenure` (0.0164), `InternetService_Fiber optic` (0.0142), `contract_tenure` (0.0071) and `fiber_no_support` (0.0068) highest. Engineered features appear in the top ranks, but the controlled ablation shows this does not translate into a stable metric improvement. `gender` and most "No internet service" dummies remain low value.

## Conclusion

Feature engineering is implemented and tested, but the ablation does not justify adopting it for a production replacement. The selected C6 candidate used all engineered groups because the Optuna study optimized on that representation; the ablation result is disclosed as a negative experiment. A simpler baseline-feature XGBoost achieved effectively identical PR-AUC and should be preferred for production unless later evidence supports added complexity.
