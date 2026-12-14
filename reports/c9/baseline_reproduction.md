# C9 Baseline Reproduction

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

| Candidate | ROC-AUC | PR-AUC | F1 | Brier | Log loss | Fit s | Inference s/row |
|---|---:|---:|---:|---:|---:|---:|---:|
| production_equivalent | 0.8473 | 0.6645 | 0.5912 | 0.1341 | 0.4138 | 2.59 | 0.000002 |
| c6_candidate | 0.8497 | 0.6668 | 0.5894 | 0.1332 | 0.4115 | 3.01 | 0.000001 |
| c7_candidate | 0.8485 | 0.6620 | 0.5844 | 0.1338 | 0.4135 | 3.52 | 0.000002 |
| logistic_original | 0.8449 | 0.6521 | 0.5990 | 0.1356 | 0.4180 | 1.29 | 0.000000 |