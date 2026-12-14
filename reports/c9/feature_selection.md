# C9 Feature Selection

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

- k=20: ROC-AUC=0.8486, PR-AUC=0.6610, F1=0.5861
- k=30: ROC-AUC=0.8486, PR-AUC=0.6635, F1=0.5904
- k=40: ROC-AUC=0.8497, PR-AUC=0.6663, F1=0.5919
- k=all: ROC-AUC=0.8501, PR-AUC=0.6687, F1=0.5918