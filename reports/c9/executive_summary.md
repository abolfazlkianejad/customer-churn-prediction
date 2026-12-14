# C9 Executive Summary

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Adaptive model-selection risk is explicitly present: C5-C9 reused the same development partition. Nested CV is the conservative estimate.

Baseline champion by OOF PR-AUC: `c6_candidate`.
Best feature hypothesis: `c9_minus_charges_nonlinear`.
Nested selected candidates: ['c6_candidate', 'c6_candidate', 'c6_candidate', 'c6_candidate', 'c6_candidate'].
Final decision: **NO CLEAR WINNER**.

No historical test labels were evaluated or used for C9 selection.