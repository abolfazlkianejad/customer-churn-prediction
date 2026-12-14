# C9 Model Selection

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Decision: **NO CLEAR WINNER**.

Selected candidate: `c6_candidate`.

Selection uses nested PR-AUC, ROC-AUC, fold stability, CIs, calibration, segments, complexity and production compatibility.
- Baseline production_equivalent: PR-AUC=0.6645, ROC-AUC=0.8473
- Baseline c6_candidate: PR-AUC=0.6668, ROC-AUC=0.8497
- Baseline c7_candidate: PR-AUC=0.6620, ROC-AUC=0.8485
- Baseline logistic_original: PR-AUC=0.6521, ROC-AUC=0.8449

Paired nested PR-AUC deltas vs production-equivalent (5 outer folds):
- c6_candidate: delta=+0.0046, 95% CI=[-0.0007, +0.0098]
- c7_candidate: delta=+0.0003, 95% CI=[-0.0042, +0.0057]
- c9_optimized: delta=+0.0010, 95% CI=[-0.0032, +0.0053]

Nested PR-AUC by candidate: production_equivalent=0.6643, c6_candidate=0.6689, c7_candidate=0.6646, c9_optimized=0.6654