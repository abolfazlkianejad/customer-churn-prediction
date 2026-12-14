# C7 Data Quality Report

## Dataset

- Source: `data/raw/telco_customer_churn.csv`; SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- Dimensions: 7,043 rows x 21 columns; 19 raw model fields + `customerID` + `Churn`.
- Target: 1,869 `Yes` (26.54%) / 5,174 `No` (73.46%).

## Missing values

Only `TotalCharges` has blanks: 11 rows, all with `tenure=0`. These are treated as missing numeric values and imputed with a training-fold median when the raw column is used; the C6/C7 engineered `total_charges_filled` sets them to zero because zero tenure implies zero accumulated charge. No rows are removed.

## Duplicates and label conflicts

- Exact duplicate rows: 0. Duplicate `customerID`: 0.
- Duplicate feature vectors excluding `customerID` and `Churn`: 73 rows.
- Feature vectors with conflicting labels: 18 groups.
- These are retained: removing them would alter the historical dataset and could hide genuine ambiguity. They are disclosed as a limitation and motivate future customer-group-aware validation.

## Numeric distributions

| Column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tenure | 7043 | 32.37 | 24.56 | 0 | 9 | 29 | 55 | 72 |
| MonthlyCharges | 7043 | 64.76 | 30.09 | 18.25 | 35.50 | 70.35 | 89.85 | 118.75 |
| TotalCharges | 7032 | 2283.30 | 2266.77 | 18.80 | 401.45 | 1397.48 | 3794.74 | 8684.80 |

`TotalCharges` is strongly collinear with `tenure * MonthlyCharges`; engineered per-tenure averages and residuals are tested via ablation rather than assumed useful.

## Categorical / leakage

- Declared categories in `configs/data.yaml` are respected. Unknown categories are rejected by `validate_dataset`; `OneHotEncoder(handle_unknown='ignore')` is a secondary safeguard.
- `customerID` is never a model feature; `Churn` is never an input. No target-derived columns exist.
- All features used by C7 are available at prediction time from the raw API schema.

## Decision

No observations are removed and no missing values are silently repaired. Preprocessing decisions are recorded in `c7_evaluation_protocol.md`.
