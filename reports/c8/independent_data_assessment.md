# C8 Independent Data Assessment

## Repository search

Inspected `data/raw/`, `data/processed/`, `docs/`, `README.md`, `reports/`, and all experiment scripts. Available data files:

- `data/raw/telco_customer_churn.csv` — 7,043x21 IBM Telco Customer Churn, SHA-256 `16320c9c...`.
- `data/raw/telco_customer_churn_cleaned.csv` — derived copy: `MonthlyCharges` reformatted (e.g. `84` to `84.0`) and 11 blank `TotalCharges` values set to `0`. It is not an independent cohort.
- `data/processed/{train,validation,test}.csv` — split copies of the same source, not new data.

No other churn dataset, external cohort, or differently sourced customer table exists in the repository. Documentation references only the IBM Telco dataset.

## External research attempt

An external web search for a licensed, compatible churn dataset was attempted during C8 and failed with HTTP 402 (search provider unavailable). No dataset was downloaded or fabricated. No license-compatible external dataset was integrated.

## Compatibility assessment

A genuinely independent validation set would require: documented provenance, usage permission/license, compatible churn target, comparable prediction-time features, and a demonstrably different population. None is available in the repository. A similarly named column in another dataset would not guarantee equivalent meaning, and merging unrelated datasets would introduce distribution and schema mismatch.

## Decision

**Independent external validation unavailable.**

C8 therefore uses the strongest defensible internal evidence: repeated stratified CV on the development partition (train + validation), nested CV for selection-optimism estimation, paired bootstrap confidence intervals, segment/error analysis, and controlled distribution-shift robustness tests. The historical test split is excluded from all C8 model selection, threshold decisions, calibration and feature choices; it is not described as fresh or untouched.
