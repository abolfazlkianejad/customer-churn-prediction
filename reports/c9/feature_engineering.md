# C9 Feature Engineering

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Each hypothesis is tested with fixed XGBoost parameters and fold-local preprocessing.

| Feature set | Hypothesis | ROC-AUC | PR-AUC | F1 |
|---|---|---:|---:|---:|
| original | Original 19 raw fields; reference representation | 0.8500 | 0.6679 | 0.5890 |
| c6_all | C6 lifecycle/financial/contract/service/profile groups | 0.8497 | 0.6668 | 0.5894 |
| c7_all | C7 additions beyond C6 | 0.8494 | 0.6651 | 0.5930 |
| c9_all | C9 targeted nonlinear and interaction hypotheses | 0.8495 | 0.6672 | 0.5865 |
| c6_plus_c9 | C6 plus C9 targeted additions | 0.8495 | 0.6666 | 0.5902 |
| c7_plus_c9 | C7 plus C9 targeted additions | 0.8494 | 0.6656 | 0.5886 |
| all_groups | All engineered groups combined | 0.8494 | 0.6656 | 0.5886 |
| c6_minus_lifecycle | C6 without lifecycle to test group necessity | 0.8497 | 0.6663 | 0.5879 |
| c6_minus_financial | C6 without financial to test group necessity | 0.8500 | 0.6682 | 0.5918 |
| c6_minus_contract | C6 without contract to test group necessity | 0.8500 | 0.6673 | 0.5896 |
| c6_minus_service | C6 without service to test group necessity | 0.8493 | 0.6659 | 0.5898 |
| c6_minus_profile | C6 without profile to test group necessity | 0.8498 | 0.6668 | 0.5930 |
| c7_minus_lifecycle | C7 without lifecycle to test group necessity | 0.8496 | 0.6641 | 0.5899 |
| c7_minus_financial | C7 without financial to test group necessity | 0.8495 | 0.6662 | 0.5891 |
| c7_minus_contract | C7 without contract to test group necessity | 0.8495 | 0.6649 | 0.5895 |
| c7_minus_service | C7 without service to test group necessity | 0.8491 | 0.6641 | 0.5910 |
| c7_minus_profile | C7 without profile to test group necessity | 0.8490 | 0.6644 | 0.5895 |
| c7_minus_c7_interactions | C7 without c7_interactions to test group necessity | 0.8497 | 0.6668 | 0.5894 |
| c9_minus_tenure_nonlinear | C9 without tenure_nonlinear to test group necessity | 0.8495 | 0.6673 | 0.5901 |
| c9_minus_charges_nonlinear | C9 without charges_nonlinear to test group necessity | 0.8503 | 0.6685 | 0.5889 |
| c9_minus_contract_service | C9 without contract_service to test group necessity | 0.8499 | 0.6682 | 0.5882 |