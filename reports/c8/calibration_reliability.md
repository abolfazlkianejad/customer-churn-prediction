# C8 Calibration Reliability

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

| Method | Brier | Log loss | ECE | ROC-AUC |
|---|---:|---:|---:|---:|
| uncalibrated | 0.1332 | 0.4115 | 0.0149 | 0.8497 |
| platt | 0.1344 | 0.4188 | 0.0313 | 0.8495 |
| isotonic | 0.1338 | 0.4252 | 0.0065 | 0.8458 |

Calibration was fitted with cross-validation on OOF development predictions; no test labels were used.
