# C8 Robustness Analysis

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Train-vs-validation distribution checks (unsupervised):

- tenure: {'psi': 0.01545775341484752, 'ks': {'statistic': 0.02782938410473912, 'p_value': 0.5006217711541461}, 'missing_train': 0.0, 'missing_validation': 0.0}
- MonthlyCharges: {'psi': 0.013706090222210688, 'ks': {'statistic': 0.030649164054336486, 'p_value': 0.37859337658551984}, 'missing_train': 0.0, 'missing_validation': 0.0}
- TotalCharges: {'psi': 0.01404279872393324, 'ks': {'statistic': 0.03487560422922886, 'p_value': 0.23523563826595736}, 'missing_train': 0.0014198782961460446, 'missing_validation': 0.001893939393939394}
- SeniorCitizen: {'psi': 0.001829933760931202, 'ks': {'statistic': 0.016028566599053384, 'p_value': 0.9757701276862994}, 'missing_train': 0.0, 'missing_validation': 0.0}
- Contract: {'js': {'js_divergence': 0.0001838328502856354}, 'unseen_validation_categories': []}
- InternetService: {'js': {'js_divergence': 8.588829298336988e-05}, 'unseen_validation_categories': []}
- PaymentMethod: {'js': {'js_divergence': 6.812300111476194e-05}, 'unseen_validation_categories': []}

Controlled synthetic perturbations on validation rows:

- numeric_jitter: {'mean_abs_probability_change': 0.003654701169580221, 'label_change_rate_at_0_5': 0.00946969696969697}
- missingness: {'mean_abs_probability_change': 0.002738389652222395, 'label_change_rate_at_0_5': 0.002840909090909091}
- unknown_category: {'mean_abs_probability_change': 0.048352956771850586, 'label_change_rate_at_0_5': 0.08143939393939394}
- extreme_valid: {'mean_abs_probability_change': 0.030612753704190254, 'label_change_rate_at_0_5': 0.04071969696969697}

Synthetic stress results are not evidence of real-world distribution shift.
