# C8 Statistical Reliability

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Paired bootstrap deltas versus the production-equivalent baseline (1000 resamples, seed 42):

| Candidate | Metric | Delta | 95% CI | Includes 0 |
|---|---|---:|---:|---|
| c6_candidate | roc_auc | +0.0024 | [+0.0000, +0.0048] | False |
| c6_candidate | pr_auc | +0.0022 | [-0.0045, +0.0090] | True |
| c6_candidate | f1 | -0.0017 | [-0.0132, +0.0095] | True |
| c7_candidate | roc_auc | +0.0011 | [-0.0013, +0.0035] | True |
| c7_candidate | pr_auc | -0.0026 | [-0.0094, +0.0042] | True |
| c7_candidate | f1 | -0.0066 | [-0.0175, +0.0039] | True |
| logistic_original | roc_auc | -0.0026 | [-0.0066, +0.0014] | True |
| logistic_original | pr_auc | -0.0125 | [-0.0250, +0.0008] | True |
| logistic_original | f1 | +0.0074 | [-0.0065, +0.0207] | True |

Nested CV: outer 5-fold, inner 3-fold, PR-AUC selection objective.
- Fold 0: selected=xgb_c7, outer PR-AUC=0.6640, outer ROC-AUC=0.8570
- Fold 1: selected=xgb_c7, outer PR-AUC=0.6573, outer ROC-AUC=0.8486
- Fold 2: selected=xgb_c7, outer PR-AUC=0.6637, outer ROC-AUC=0.8527
- Fold 3: selected=xgb_c7, outer PR-AUC=0.6916, outer ROC-AUC=0.8515
- Fold 4: selected=xgb_c7, outer PR-AUC=0.6463, outer ROC-AUC=0.8385

Paired CIs are the primary evidence; no superiority is claimed when intervals include zero.
