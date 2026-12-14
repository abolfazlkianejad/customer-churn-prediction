# C10 Historical Evidence Verification

## Method

Actual report JSON/Markdown files and saved bundles were read; the numbers supplied in the C10 brief were compared against them. Values below are rounded to 4 decimals. Each table is tied to one evaluation protocol. Metrics from different protocols are deliberately not merged into a single leaderboard.

## Verified: C8/C9 repeated development OOF (5x2 stratified CV, development rows only)

Source: `reports/c8/results/comparison_results.json`, `reports/c9/results/baseline_results.json` (identical values in both).

| Candidate | ROC-AUC | PR-AUC | F1 @0.5 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Production-equivalent | 0.8473 | 0.6645 | 0.5912 | 0.1341 | 0.4138 |
| C6 candidate | 0.8497 | 0.6668 | 0.5894 | 0.1332 | 0.4115 |
| C7 candidate | 0.8485 | 0.6620 | 0.5844 | 0.1338 | 0.4135 |
| Logistic original | 0.8449 | 0.6521 | 0.5990 | 0.1356 | 0.4180 |

These match the C10 brief exactly. They are OOF metrics on the development partition, not holdout metrics.

Fold-level PR-AUC summaries (percentile bootstrap over folds):

| Candidate | Mean | 95% CI | Min | Max |
|---|---:|---:|---:|---:|
| Production-equivalent | 0.6640 | [0.6514, 0.6796] | 0.6388 | 0.7171 |
| C6 | 0.6692 | [0.6565, 0.6845] | 0.6368 | 0.7203 |
| C7 | 0.6651 | [0.6531, 0.6800] | 0.6357 | 0.7161 |
| Logistic | 0.6550 | [0.6415, 0.6705] | 0.6261 | 0.7010 |

## Verified: C8 paired bootstrap deltas vs production-equivalent (development OOF)

Source: `reports/c8/results/paired_comparisons.json`.

| Candidate | Metric | Delta | 95% CI | Includes 0 |
|---|---|---:|---:|---|
| C6 | ROC-AUC | +0.0024 | [0.0000, 0.0048] | boundary |
| C6 | PR-AUC | +0.0022 | [-0.0045, 0.0090] | yes |
| C6 | F1 | -0.0017 | [-0.0132, 0.0095] | yes |
| C7 | PR-AUC | -0.0026 | [-0.0094, 0.0042] | yes |
| Logistic | PR-AUC | -0.0125 | [-0.0250, 0.0008] | yes |

C6's ROC-AUC interval touches zero at its lower bound; its PR-AUC interval includes zero. No defensible superiority.

## Verified: C8 nested CV (different protocol)

Source: `reports/c8/results/nested_cv_results.json`. Outer 5-fold, inner 3-fold, comparing only `xgb_c7` against `logistic_original` (no model hyperparameter search).

- Selected `xgb_c7` in all 5 outer folds.
- Outer PR-AUC: 0.6640, 0.6573, 0.6637, 0.6916, 0.6463 (mean 0.6646).
- Outer ROC-AUC: 0.8570, 0.8486, 0.8527, 0.8515, 0.8385.

This protocol does not compare production-equivalent or C6 and must not be read as evidence that C7 beats them. The C10 brief's statement "C7 was selected in all five nested outer folds when compared against Logistic Regression" is accurate.

## Verified: C9 nested CV (outer 5-fold, inner 3-fold with 12-trial inner search)

Source: `reports/c9/results/nested_summary.json`, `nested_paired_comparisons.json`, `nested_cv_results.json`.

| Candidate | Nested PR-AUC | 95% CI | Paired delta vs production | 95% CI |
|---|---:|---:|---:|---:|
| Production-equivalent | 0.6643 | [0.6547, 0.6797] | — | — |
| C6 | 0.6689 | [0.6577, 0.6817] | +0.0046 | [-0.0007, 0.0098] |
| C7 | 0.6646 | [0.6533, 0.6791] | +0.0003 | [-0.0042, 0.0057] |
| C9 optimized | 0.6654 | [0.6532, 0.6799] | +0.0010 | [-0.0032, 0.0053] |

These match the C10 brief. The inner loop selected C6 in all five outer folds. Every paired interval includes zero.

## Verified: saved production bundle metadata (single validation split)

Source: `artifacts/models/model_metadata.json`.

- Selected model: XGBoost; 45 features; decision threshold 0.46 from the validation split (criterion `weighted_score`).
- Validation metrics: ROC-AUC 0.8459, average precision 0.6431, F1 0.5880, Brier 0.1359, log loss 0.4175.
- This is one split's metrics and is a different quantity from the repeated OOF values above.

## Previously inspected historical test results (preserved, not used for any C10 decision)

These are saved historical results. The test partition was inspected in earlier phases; it is not a fresh, untouched holdout and is not independent evidence.

| Source bundle | ROC-AUC | PR-AUC / AP | F1 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Production (metadata `final_test`, threshold 0.46) | 0.8376 | 0.6637 | 0.5824 | 0.1375 | 0.4238 |
| C6 (C7 `c7_final_comparison.json`, threshold 0.33) | 0.8446 | 0.6744 | 0.6422 | 0.1354 | 0.4167 |
| C7 (C7 `c7_final_comparison.json`, threshold 0.37) | 0.8470 | 0.6774 | 0.6226 | 0.1348 | 0.4149 |

C7's own comparison file records `test_disclosure: "historical test set previously inspected; used once for confirmation"`. The C6 final report likewise states the test set was previously inspected. These numbers must not justify promotion.

## Operational measurements (separate protocol)

- C10 local runtime (this machine, `reports/c10/runtime_performance_report.md`): production single-row end-to-end median 6.20 ms; C6 candidate 15.99 ms. Load medians 0.043 s vs 0.040 s. Not production benchmarks.
- Earlier C6 report claimed ~0.0035 ms/row inference on a 200-row batch; C10 measured model prediction medians of 0.60-0.85 ms per call. These are different scopes (per-row batch mean vs per-call latency on this hardware) and should not be compared directly.

## Discrepancies found and their resolution

1. **C6 PR-AUC CI differs between protocols.** C6 final report: [0.6524, 0.6861]; C8 repeated OOF: [0.6565, 0.6845]. Same point estimate (~0.6692), different interval construction (C6's own CV t-interval vs C8's percentile bootstrap over repeated folds). Each is authoritative only within its own protocol; neither is a test-set claim.
2. **C8 champion vs C8 nested selection.** `selection_results.json` names C6 champion by pooled OOF PR-AUC, while the nested protocol selected `xgb_c7`. Not a contradiction: nested compared only C7 vs logistic. Use C6 for the pooled comparison and C7's nested result only for that restricted comparison.
3. **C7 own test PR-AUC 0.6774 vs C8 OOF 0.6620.** Different protocols (historical test vs development OOF). The test value is higher and must not be treated as expected generalization.
4. **C9 optimized full-development OOF (0.6687) vs nested (0.6654).** A drop of ~0.0033 when tuning moved inside outer folds; this is direct evidence of selection optimism.
5. **Production metadata schema lacks a `model.kind` field** that C8/C9 bundle metadata has. This is a schema-version difference, not an integrity problem; the loader validates the production metadata successfully.

## Authoritative sources

- Development OOF comparisons: C8/C9 `comparison_results.json` / `baseline_results.json`.
- Nested estimates: C9 `nested_summary.json` and `nested_paired_comparisons.json` (C8 nested only for its restricted C7-vs-logistic protocol).
- Production bundle facts: `artifacts/models/model_metadata.json` plus the integrity-verified artifacts.
- Historical test numbers: the saved production/C6/C7 artifacts, labeled as previously inspected.

No historical report was modified.
