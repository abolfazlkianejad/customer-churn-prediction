# C7 Class Imbalance Report

Development prevalence is 26.5% churn. All strategies were applied inside training folds only; validation folds were never resampled.

| Model | Strategy | PR-AUC | Precision | Recall | F1 | Bal-Acc | MCC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic | none | 0.6632 | 0.6709 | 0.5327 | 0.5939 | 0.7192 | 0.4746 |
| Logistic | class_weight | 0.6627 | 0.5240 | 0.7960 | 0.6320 | 0.7675 | 0.4815 |
| Logistic | random over | 0.6612 | 0.5233 | 0.7846 | 0.6279 | 0.7633 | 0.4750 |
| Logistic | random under | 0.6589 | 0.5243 | 0.7890 | 0.6300 | 0.7653 | 0.4782 |
| Logistic | SMOTENC | 0.6395 | — | 0.7028 | 0.6212 | — | — |
| Linear SVM | none | 0.6603 | 0.6863 | 0.4987 | 0.5777 | 0.7082 | 0.4660 |
| Linear SVM | class_weight | 0.6624 | 0.5244 | 0.7953 | 0.6318 | 0.7638 | 0.4762 |
| Linear SVM | random over | 0.6609 | 0.5244 | 0.7846 | 0.6287 | 0.7638 | 0.4762 |
| Linear SVM | random under | 0.6590 | 0.5242 | 0.7903 | 0.6303 | 0.7657 | 0.4788 |
| Linear SVM | SMOTENC | 0.6384 | — | 0.7047 | 0.6205 | — | — |

`scale_pos_weight` variants for logistic/Linear SVM were no-ops and are omitted. SMOTENC initially failed because `customerID` remained in the sampling frame; after restricting the frame to declared features it ran and clearly reduced PR-AUC. Synthetic oversampling of mixed categorical/numeric Telco data is not beneficial here.

**Decision:** no imbalance strategy was adopted for the final candidate. Class weighting raises recall/F1 but reduces precision to ~0.52, which is only appropriate under an explicitly recall-first business policy. The selected policy uses threshold adjustment instead.
