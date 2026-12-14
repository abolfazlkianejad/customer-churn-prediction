# C10 Final Model Decision

## Decision

**`PRODUCTION_MODEL_RETAINED`**

**Winner status: `NO CLEAR WINNER`**

The current production XGBoost bundle remains the model for the current public release. No experimental candidate is approved for production. The C6 candidate remains experimental only.

## Candidates considered

| Candidate | Location | Features | Threshold | Status |
|---|---|---:|---:|---|
| Production XGBoost | `artifacts/models/` | 45 | 0.46 (validation) | Production |
| C6 candidate | `artifacts/c8|c9/candidate_bundle/` | 66 | 0.33 (development OOF) | Experimental |
| C7 candidate | `artifacts/c7/candidate_bundle/` | 74 | 0.37 (development OOF) | Experimental |
| C9 optimized | No standalone bundle; nested-CV definition only | varies | inner-fold | Experimental result |
| Logistic original | No saved bundle | 45 | 0.5 | Baseline only |

The C8 and C9 candidate bundles contain the same C6 model bytes (`228439F6D6BE`), so they represent one candidate, not two independent ones.

## Predictive evidence

Repeated development OOF (5x2):

- C6 has the highest pooled PR-AUC (0.6668) and ROC-AUC (0.8497), and the best Brier (0.1332) and log loss (0.4115) among the four main candidates.
- Differences are small: C6 PR-AUC is +0.0022 vs production-equivalent, and its paired 95% CI includes zero ([-0.0045, 0.0090]).
- C6's F1 at 0.5 (0.5894) is lower than production (0.5912) and logistic (0.5990).
- C7 and logistic do not improve PR-AUC over production.

Nested CV (the conservative estimate, C9 protocol):

- Production 0.6643, C6 0.6689, C7 0.6646, C9 optimized 0.6654.
- All paired deltas vs production include zero: C6 [-0.0007, 0.0098], C7 [-0.0042, 0.0057], C9 [-0.0032, 0.0053].
- The C8 nested protocol selected C7 over logistic, while the C9 nested protocol selected C6 over the other baselines. These protocols compare different candidate sets, so their winners are not comparable.

Selection optimism: C9's optimized full-development OOF PR-AUC was 0.6687 (CatBoost); under true nested selection it fell to 0.6654. This is direct evidence that small development-set gains do not replicate.

## Calibration evidence

- C6 OOF: uncalibrated Brier 0.1332, log loss 0.4115, ECE 0.0149. Isotonic reduced ECE to 0.0065 but worsened log loss to 0.4252 and ROC-AUC to 0.8458. No calibrator was retained.
- Production bundle: no calibrator; metadata reports Brier 0.1359 on validation.
- Calibration does not favor promoting any candidate.

## Segment weaknesses

At threshold 0.50 the C6 candidate (like the production model in C8) has zero recall for `Contract=One year`, `Contract=Two year`, and `InternetService=No`; at 0.33 recall appears in some low-prevalence segments but precision remains low and sample sizes are limited. Feature engineering did not fix these segments without hurting overall performance. Segment differences are descriptive, not causal or fairness findings.

## Engineering quality

- All bundles (production, C7, C8, C9) pass `load_validated_bundle`: metadata schema, runtime compatibility, integrity manifest, feature-name/count parity, model and preprocessor contracts.
- Predictions are deterministic for all bundles on the same input.
- C6/C7 candidate metadata is more complete than production metadata (records preprocessor, feature groups, experimental status).
- C6/C7 preprocessors are custom project classes; production uses the established `ColumnTransformer` pipeline. Both are validated, but candidate preprocessing adds code maintenance surface.
- C8/C9 `final_test_report.json` correctly contains no test metrics (`evaluated=false`).

## Operational quality

- Bundle size: production 802,998 bytes; C6 300,233 bytes.
- Warm load median: production 0.043 s; C6 0.040 s.
- Single-row end-to-end median: production 6.20 ms; C6 15.99 ms (C6 preprocessing is ~2.7x slower because of the extra engineered features). Both are far below interactive latency budgets.
- Cold start (fresh process, import + load production): 3.44-3.70 s locally.
- Differences are small in absolute terms and do not establish one model as operationally superior.

## Why the alternatives were not selected

- **C6:** best point estimates but no statistically defensible superiority; threshold 0.33 was optimized on development OOF and not independently validated; lower F1 at 0.5; zero recall in low-prevalence segments; custom preprocessing.
- **C7:** no PR-AUC gain over production; more features and slower; its nested win in C8 was against logistic only.
- **C9 optimized:** no standalone artifact, and its nested estimate (0.6654) is not above C6.
- **Logistic:** lower PR-AUC/ROC-AUC and higher Brier/log loss, despite slightly better F1 at 0.5.

## Additional evidence required to promote a candidate

1. A genuinely independent cohort (external or newly collected) untouched by C5-C9.
2. A pre-registered model and threshold policy, evaluated once on that cohort.
3. A pre-specified minimum meaningful effect (e.g., PR-AUC delta with a paired CI excluding zero).
4. Nested CV with more outer repetitions and a fixed inner budget, reproducing the candidate's advantage.
5. Calibration validation on independent data.
6. Segment performance with adequate sample sizes and a fairness review if used operationally.
7. Monitoring, rollback, and human-review controls for any real deployment.

Until then, production remains unchanged and the C6/C7 candidates remain experimental.
