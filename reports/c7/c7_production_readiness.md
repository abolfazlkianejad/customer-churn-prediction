# C7 Production Readiness

## Compatibility verified

- Candidate bundle: `artifacts/c7/candidate_bundle/` with model, preprocessing pipeline, metadata, comparison, final-test report, full training configuration, dependency versions and SHA-256 integrity.
- Loaded successfully through `load_validated_bundle` with models/reports/config directories overridden; schema, runtime versions, integrity and feature/model contracts passed.
- `predict_from_raw` on three historical test rows produced valid labels/probabilities with threshold 0.37.
- FastAPI `TestClient` health returned 200 and single prediction returned 200 with the bundle threshold. Authentication, endpoint names, request/response schemas and batch behaviour were not changed.
- Production bundle `artifacts/models/` was not modified.

## Training/inference parity

- `C7Preprocessor` coerces numeric strings, applies row-wise engineered features, imputes/scales/encodes with fold-local fit, and exposes `transform` plus `get_feature_names_out` exactly as the inference contract expects.
- Unknown categories are ignored by `OneHotEncoder` after strict raw validation; missing numeric values are imputed by the training-fitted median; `customerID` is excluded.
- Feature order is deterministic through `feature_columns_c7` and verified by the saved feature-name list (count recorded in metadata).
- Bundle metadata records the full feature-group tuple, scale flag, collapse flag, seed, folds, Optuna objective and best parameters, fixing the C6 reproducibility defect.

## Reliability warnings

- Candidate is not deployed. Ranking improves over production/C6, but recall regresses versus C6 and precision regresses versus production.
- EBM and SMOTENC-based deployment were not retained; SMOTENC reduced PR-AUC.
- No drift monitoring, artifact signing, or production load testing exists.
- Historical test set was previously inspected; no fresh external holdout exists.

**Decision:** technically compatible and safely staged as a separate bundle, but not approved for production replacement without business policy review and ideally a fresh customer cohort.
