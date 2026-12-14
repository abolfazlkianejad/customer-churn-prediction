# C10 Prediction Contract Audit

## Contract path

Raw JSON record -> `predict_from_raw` (`src/smartpredict/models/inference.py`) -> dataset contract validation (`DatasetSchema.from_spec` + `validate_dataset`) -> `prepare_features_frame` -> saved bundle `preprocessor.transform` -> saved model `predict_proba` -> positive-class probability -> threshold comparison -> `InferenceResult` -> `PredictionResponse`.

`predict_from_raw` never calls `fit` or `fit_transform`. The preprocessor and model are the objects loaded by `load_validated_bundle` from the validated bundle directory. The API does not construct a second preprocessing implementation.

## Input validation findings (real production bundle, local TestClient)

| Scenario | Status | Observed behavior |
|---|---:|---|
| Valid raw record | 200 | One label, one probability, threshold returned |
| Missing `tenure` | 400 | `validation_failed` / `MISSING_COLUMNS` |
| `Contract=Lifetime` | 400 | `validation_failed` / `UNEXPECTED_CATEGORY` |
| `MonthlyCharges="not-a-number"` | 400 | `validation_failed` / `INVALID_NUMERIC` |
| Extreme but valid values (`tenure=72`, `MonthlyCharges=150`, `TotalCharges=10000`) | 200 | Prediction returned |
| Duplicate `customerID` in a batch | 400 | `validation_failed` / `DUPLICATE_ID` |
| Empty batch | 422 | Pydantic `too_short` on `records` |
| Batch over configured limit | 400 | Explicit batch-size message |
| Body over `max_request_bytes` | 413 | `request_too_large` |

Required fields are the 20 declared columns other than the target `Churn`; `Churn` is optional and ignored for inference. `customerID` is required for traceability but is excluded from model features (the 45 feature names contain no `customerID`). Unknown *columns* are ignored (`extra_fields_ignored=true`); unknown *category values* are rejected by the dataset contract.

## Output semantics

`PredictionResponse` contains:

- `labels`: integer binary churn labels.
- `probabilities`: positive-class (`Churn=Yes`) probabilities from `predict_proba[:, 1]`.
- `feature_names`: the saved preprocessor's transformed names.
- `customer_ids`: input identifiers, in order.
- `n_records`: record count.
- `threshold`: the applied decision threshold (0.46 for production).

Verified on a live local prediction: every returned label equals `1` exactly when the probability is `>= 0.46` (`label_probability_consistency = true`). Probabilities are threshold-independent; only labels depend on the threshold.

The response does **not** include a risk category, and none was invented. It exposes the probability, the predicted label, and the threshold, which is exactly what the current implementation supports.

## Preprocessing consistency

- `load_validated_bundle` reads `artifacts/models/preprocessing_pipeline.joblib` and `best_model.joblib`; the API dependency returns those exact objects.
- `predict_from_raw` applies `prepare_features_frame` followed by the loaded transformer.
- Feature-name/count parity between metadata, preprocessor, and model is enforced by the loader (`validate_loaded_objects`).
- No code path in the API loads C6/C7/C9 preprocessors for the production bundle.

## Probability/label caveats

- The probability is a model score, not a calibrated real-world churn rate. Calibration diagnostics in C8/C9 did not establish an accepted calibrator.
- The threshold 0.46 comes from validation-split `weighted_score` selection; the C6 candidate's 0.33 comes from development OOF F1. They are different policies and are not interchangeable.
- The target is the IBM Telco `Churn` label; segment and causal claims are not supported.
- No risk category or business-action semantics exist in the API.
