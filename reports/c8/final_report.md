# C8 Final Report

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

## Executive summary

Confirmed weaknesses: previously inspected historical test, absence of external data, overlapping paired CIs, segment weaknesses, and feature-engineering results that did not improve PR-AUC. Champion for further investigation: `c6_candidate`.

1. Weaknesses discovered: test-set inspection history, no independent cohort, unstable small differences, segment-level FNR variation.
2. Confirmed: C6 metadata incompleteness, C7 ensemble duplicate, SMOTENC frame error, C7 interactions negative (prior phases).
3. Independent external validation: unavailable.
4. Champion stability: see fold summary in `results/comparison_results.json`.
5. Uncertainty: paired bootstrap CIs in `results/paired_comparisons.json`.
6. Weakest segments: see `segment_performance.md`.
7. Error patterns: see `error_analysis.md`.
8. Distribution shift: limited train-vs-validation drift; see `robustness_analysis.md`.
9. Perturbation sensitivity: see `robustness_analysis.md`.
10. Threshold policies: see `business_threshold_analysis.md`.
11. Strongest overall evidence: development OOF PR-AUC/ROC-AUC plus calibration and stability.
12. Clear superiority over production: not established.
13. Production-ready candidate: none.
14. Limitations: no external data, historical test previously inspected, synthetic perturbations only, no statistical winner.
15. Next phase: obtain a genuinely independent cohort and pre-register decision policy.

## Final decision: NO CLEAR WINNER

Reproduce with `python -B scripts/c8_validation.py` using seed 42. No commits or pushes were performed.
