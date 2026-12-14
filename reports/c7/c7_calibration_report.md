# C7 Calibration Report

Calibration was fitted with 5-fold CV on OOF development predictions only; no test labels were used. ECE is the 10-bin weighted mean absolute gap between mean predicted probability and observed rate.

| Method | Brier | Log loss | ECE |
|---|---:|---:|---:|
| Uncalibrated | 0.1338 | 0.4135 | 0.0203 |
| Platt scaling | 0.1350 | 0.4204 | 0.0335 |
| Isotonic regression | 0.1336 | 0.4284 | 0.0114 |

Isotonic reduced ECE but worsened log loss; Platt worsened both Brier and ECE. No calibrator was retained. Reliability plot: `reports/c7/plots/c7_calibration.png`. Probabilities remain uncalibrated by design and should not be interpreted as exact churn rates.
