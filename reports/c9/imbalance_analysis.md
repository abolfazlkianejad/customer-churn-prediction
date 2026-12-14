# C9 Imbalance Analysis

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

- none: PR-AUC=0.6687, precision=0.6685, recall=0.5309, F1=0.5918, Brier=0.1329
- auto_class_weights_balanced: PR-AUC=0.6686, precision=0.5222, recall=0.7916, F1=0.6293, Brier=0.1598
- auto_class_weights_sqrt: PR-AUC=0.6690, precision=0.5990, recall=0.6839, F1=0.6386, Brier=0.1395
- class_weights_2.0: PR-AUC=0.6686, precision=0.5761, recall=0.7292, F1=0.6437, Brier=0.1452
- class_weights_3.0: PR-AUC=0.6690, precision=0.5168, recall=0.8155, F1=0.6326, Brier=0.1642
- class_weights_4.0: PR-AUC=0.6692, precision=0.4816, recall=0.8571, F1=0.6167, Brier=0.1831