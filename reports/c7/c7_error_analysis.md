# C7 Error Analysis

Analysis uses OOF development predictions for the selected tuned XGBoost at threshold 0.37.

- False positives: 713
- False negatives: 508
- High-confidence incorrect predictions (p>0.9 & y=0 or p<0.1 & y=1): 81

## Segment findings (OOF, n>=30 per segment)

| Segment | n | Churn rate | ROC-AUC | Interpretation |
|---|---:|---:|---:|---|
| Month-to-month contract | 3,303 | 0.427 | 0.759 | Largest risk pool; ranking weakest here |
| One year contract | 1,244 | 0.107 | 0.713 | Low prevalence makes precision fragile |
| Two year contract | 1,439 | 0.030 | 0.726 | Very low churn; few positives |
| Tenure 0-6 months | 1,252 | 0.527 | 0.770 | Highest churn rate; still difficult |
| Tenure 7-12 months | 612 | 0.374 | 0.805 | Better separability |
| Tenure 49-72 months | 1,891 | 0.099 | 0.806 | Low-risk segment |
| Electronic check | 2,016 | 0.451 | 0.777 | High-risk payment segment |
| Mailed check | 1,368 | 0.192 | 0.861 | Best-separated payment segment |
| Fiber optic | 2,655 | 0.420 | 0.796 | High-risk, moderately separated |
| No internet service | 1,287 | 0.069 | 0.842 | Lowest churn, best separated |

Full segment metrics: `reports/c7/c7_error_analysis.json`. These are descriptive associations, not causal effects. No protected-attribute fairness audit was performed.
