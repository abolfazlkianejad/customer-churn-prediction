# C8 Business Threshold Analysis

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

F1-optimal OOF threshold: 0.33 (F1=0.6417).

Hypothetical cost scenarios (not measured economics):

- equal_cost: threshold=0.48, cost=1150
- false_negative_x4: threshold=0.21, cost=2297
- false_positive_x4: threshold=0.76, cost=1497

Threshold changes affect precision/recall but not ROC-AUC or PR-AUC ranking.
