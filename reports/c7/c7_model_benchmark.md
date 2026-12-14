# C7 Model Benchmark

Protocol: identical repeated 5x2 stratified folds on 5,986 development rows, fold-local preprocessing, target defined as `Churn=Yes`. All values are OOF means. `RidgeClassifier` and `LinearSVC` probabilities are sigmoid transforms of decision scores, not calibrated probabilities.

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Bal-Acc | MCC | Brier | Log loss | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8474 | 0.6630 | 0.8071 | 0.6675 | 0.5309 | 0.5914 | 0.7177 | 0.4711 | 0.1341 | 0.4137 | 6.8 |
| XGBoost (Optuna) | 0.8485 | 0.6620 | 0.8079 | 0.6786 | 0.5132 | 0.5844 | 0.7127 | 0.4690 | 0.1338 | 0.4135 | 8.4 |
| Linear SVM | 0.8454 | 0.6600 | 0.8046 | 0.6871 | 0.5019 | 0.5801 | 0.7097 | 0.4684 | 0.1642 | 0.5113 | 7.1 |
| XGBoost (default) | 0.8459 | 0.6594 | 0.8057 | 0.6606 | 0.5296 | 0.5879 | 0.7157 | 0.4654 | 0.1349 | 0.4161 | 9.3 |
| Ridge Classifier | 0.8447 | 0.6585 | 0.8031 | 0.6884 | 0.4924 | 0.5742 | 0.7060 | 0.4638 | 0.1672 | 0.5189 | 5.5 |
| CatBoost native categorical | 0.8462 | 0.6577 | 0.8062 | 0.6612 | 0.5283 | 0.5873 | 0.7153 | 0.4651 | 0.1350 | 0.4156 | 253.4 |
| LightGBM | 0.8430 | 0.6539 | 0.8031 | 0.6534 | 0.5365 | 0.5892 | 0.7169 | 0.4639 | 0.1364 | 0.4204 | 16.5 |
| HistGradientBoosting | 0.8432 | 0.6524 | 0.8027 | 0.6456 | 0.5346 | 0.5849 | 0.7143 | 0.4571 | 0.1364 | 0.4203 | 23.8 |
| CatBoost OHE | 0.8434 | 0.6496 | 0.8025 | 0.6571 | 0.5189 | 0.5799 | 0.7106 | 0.4569 | 0.1365 | 0.4202 | 27.0 |
| Random Forest | 0.8409 | 0.6454 | 0.8006 | 0.6594 | 0.5157 | 0.5788 | 0.7098 | 0.4568 | 0.1371 | 0.4238 | 18.3 |
| Decision Tree | 0.8320 | 0.6325 | 0.7921 | 0.6410 | 0.4937 | 0.5578 | 0.6969 | 0.4313 | 0.1404 | 0.4311 | 6.2 |
| Extra Trees | 0.8340 | 0.6296 | 0.7948 | 0.6414 | 0.5069 | 0.5663 | 0.7023 | 0.4388 | 0.1401 | 0.4343 | 17.0 |
| RBF SVM | 0.7934 | 0.6266 | 0.7859 | 0.6833 | 0.4824 | 0.5655 | 0.7008 | 0.4545 | 0.1445 | 0.4569 | 93.0 |

Logistic Regression has the best PR-AUC and the best Brier/log-loss among calibrated-probability models; XGBoost Optuna is nearly tied and has the best ROC-AUC. CatBoost native categorical handling did not outperform OHE CatBoost enough to justify its 253 s cost. RBF SVM is clearly inferior in ranking. Per-model inference latency and serialized model size were not measured in this benchmark and are reported as unavailable, not estimated.

LightGBM 4.7.0, CatBoost 1.2.10 and imbalanced-learn 0.14.2 were installed into the isolated `.venv` for C7; dependency manifests were not changed. EBM (`interpret`) was not installed and was not benchmarked.
