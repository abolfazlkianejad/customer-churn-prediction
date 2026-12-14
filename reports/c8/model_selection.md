# C8 Model Selection

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Development champion: `c6_candidate`. Decision: **NO CLEAR WINNER**.

Evidence: PR-AUC/ROC-AUC, fold stability, paired bootstrap CIs, calibration, segments, errors, robustness and production compatibility.
- production_equivalent: PR-AUC=0.6645, ROC-AUC=0.8473, F1=0.5912, Brier=0.1341
- c6_candidate: PR-AUC=0.6668, ROC-AUC=0.8497, F1=0.5894, Brier=0.1332
- c7_candidate: PR-AUC=0.6620, ROC-AUC=0.8485, F1=0.5844, Brier=0.1338
- logistic_original: PR-AUC=0.6521, ROC-AUC=0.8449, F1=0.5990, Brier=0.1356

Historical production validation check: {'split': 'validation only', 'note': 'production model was fitted on train; validation was not used for its fit', 'threshold': 0.46, 'accuracy': 0.7888257575757576, 'precision': 0.6091954022988506, 'recall': 0.5678571428571428, 'f1': 0.5878003696857671, 'roc_auc': 0.8458923969072164, 'pr_auc': 0.643088674143404, 'brier': 0.1359119713306427, 'log_loss': 0.4174514412879944}
