# C7 Threshold Report

Thresholds were evaluated on out-of-fold development predictions only. The historical test split was never used for threshold selection.

- Selection rule: maximum OOF F1.
- Selected threshold: **0.37**.
- OOF metrics at 0.37: precision 0.6023, recall 0.6801, F1 0.6389, ROC-AUC 0.8485, PR-AUC 0.6620, balanced accuracy 0.7590, MCC 0.4992, Brier 0.1338, log loss 0.4135.
- At the C6 threshold 0.33 the OOF metrics were precision 0.5699, recall 0.7343, F1 0.6417. Moving to 0.37 raises precision by ~3.2 pp while lowering recall by ~5.4 pp and F1 by ~0.3 pp.

An illustrative cost scenario (`FP=1`, `FN=4`) is recorded per threshold in `c7_threshold_results.json`, but no measured business economics were supplied; it is not a business optimum. Precision-constrained and recall-constrained curves are available from the same grid. Plot: `reports/c7/plots/c7_threshold.png`.

ROC-AUC is threshold-independent; threshold changes must not be described as ranking improvements.
