# C10 Production Artifact and Bundle Audit

## Method

Read-only verification with the project's own `load_validated_bundle`, `predict_from_raw`, and dataset contract. No artifact was written, replaced, or copied. The production directories and all candidate bundles were audited in the same run using five raw customer rows.

## Production artifact hashes

| Artifact | SHA-256 prefix | Historical reference | Match |
|---|---|---|---|
| `artifacts/models/best_model.joblib` | `92B3F6D6975A` | `92B3F6D6975A` | Yes |
| `artifacts/models/preprocessing_pipeline.joblib` | `56166A0A2AC2` | `56166A0A2AC2` | Yes |
| `deployment/bundle/models/best_model.joblib` | `92B3F6D6975A` | same bundle copy | Yes |
| `deployment/bundle/models/preprocessing_pipeline.joblib` | `56166A0A2AC2` | same bundle copy | Yes |

The metadata integrity manifest matches the actual files (`92b3f6d6...` and `56166a0a...` full digests). No discrepancy to investigate.

## Bundle verification matrix

| Check | Production | Deployment copy | C7 candidate | C8 candidate | C9 candidate |
|---|---|---|---|---|---|
| Model artifact exists | Pass | Pass | Pass | Pass | Pass |
| Preprocessor artifact exists | Pass | Pass | Pass | Pass | Pass |
| Metadata exists | Pass | Pass | Pass | Pass | Pass |
| Integrity manifest matches actual files | Pass | Pass | Pass | Pass | Pass |
| Metadata feature count | 45 | 45 | 74 | 66 | 66 |
| Loader feature count | 45 | 45 | 74 | 66 | 66 |
| Feature names/order consistent (loader parity) | Pass | Pass | Pass | Pass | Pass |
| Model/preprocessor compatible | Pass | Pass | Pass | Pass | Pass |
| Threshold metadata valid | 0.46 | 0.46 | 0.37 | 0.33 | 0.33 |
| Dataset fingerprint present | Pass | Pass | Pass | Pass | Pass |
| Runtime/software metadata present | Pass | Pass | Pass | Pass | Pass |
| `load_validated_bundle` succeeds | Pass | Pass | Pass | Pass | Pass |
| Raw-input prediction succeeds | Pass | Pass | Pass | Pass | Pass |
| Prediction output schema | Pass | Pass | Pass | Pass | Pass |
| Deterministic (repeat identical) | Pass | Pass | Pass | Pass | Pass |

Selected model names: production `xgboost`; C7 `xgboost`; C8/C9 `c6_candidate`.

## Shared-input prediction results (five raw rows, first rows of the dataset)

| Bundle | Labels | Probabilities | Threshold |
|---|---|---|---|
| Production / deployment copy | 1,0,1,0,1 | 0.69865, 0.02295, 0.46940, 0.02171, 0.62924 | 0.46 |
| C7 candidate | 1,0,0,0,1 | 0.66400, 0.04754, 0.35319, 0.05025, 0.66882 | 0.37 |
| C8/C9 candidate | 1,0,0,0,1 | 0.69041, 0.04560, 0.32077, 0.04237, 0.67795 | 0.33 |

The production and deployment-copy predictions are identical, as expected from identical bytes.

## Observations

- The C8 and C9 candidate bundles' model artifact is byte-identical (`228439F6D6BE`), and both are the C6 XGBoost with 66 features and threshold 0.33. They are one candidate duplicated across phases.
- The production metadata uses an older schema without `model.kind`; the loader still validates it. This is a schema-version difference, not an integrity failure.
- Candidate bundle metadata explicitly declares experimental status and includes preprocessor/feature-group details. C8/C9 `final_test_report.json` declares `evaluated=false` with empty metrics; no test metrics are fabricated.
- Integrity verification establishes consistency with the manifest, not authenticity or provenance of the artifact source. Signing/trusted provenance remains a production requirement.
- No experimental artifact was copied into `artifacts/models/` or `deployment/bundle/`.
