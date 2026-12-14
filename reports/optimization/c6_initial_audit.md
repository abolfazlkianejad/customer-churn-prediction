# C6 Initial Audit

- Dataset fingerprint: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- Dimensions: 7043 x 21
- Target: {'positive': 1869, 'negative': 5174, 'rate': 0.2653698707936959}
- Missing values: {'TotalCharges': 11}
- Exact duplicate rows: 0; duplicate IDs: 0
- Duplicate feature vectors (excluding ID/target): 73; conflicting label groups: 18
- `TotalCharges` correlation with `tenure * MonthlyCharges`: 0.9996
- `customerID` is excluded from all model features; preprocessing is fitted on training rows only.
- One-hot encoding creates complementary dummies and six zero-contribution 'No internet service' columns in the baseline.
- Optuna was historically limited to 12 trials; no statistically significant XGBoost advantage over Logistic Regression was established.
- Historical test split was inspected multiple times and is not a newly untouched holdout.

## Architecture

Existing pipeline: validation -> stratified split -> training-only preprocessing -> candidate comparison -> threshold analysis -> validated joblib bundle -> FastAPI -> HTTPX dashboard.
C6 adds row-wise engineered features and a deployment-compatible preprocessing wrapper without changing the raw API input schema.
