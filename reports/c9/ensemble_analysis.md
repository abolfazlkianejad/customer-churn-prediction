# C9 Ensemble Analysis

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

OOF correlation matrix: [[1.0, 0.9913, 0.987], [0.9913, 1.0, 0.984], [0.987, 0.984, 1.0]]

- best_single: ROC-AUC=0.8497, PR-AUC=0.6668, F1=0.5894
- soft_voting: ROC-AUC=0.8503, PR-AUC=0.6687, F1=0.5918
- stacking: ROC-AUC=0.8501, PR-AUC=0.6684, F1=0.5869
High OOF correlation limits expected ensemble benefit.