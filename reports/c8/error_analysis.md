# C8 Error Analysis

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

OOF false positives: 396; false negatives: 759; high-confidence errors: 89.

- false_negative: n=759, median tenure=25.0, median monthly=74.65, missing TotalCharges=0
  - contract mix: {'Month-to-month': 0.7681, 'One year': 0.1752, 'Two year': 0.0567}
  - payment mix: {'Electronic check': 0.4005, 'Bank transfer (automatic)': 0.2029, 'Mailed check': 0.2029, 'Credit card (automatic)': 0.1937}
- false_positive: n=396, median tenure=5.0, median monthly=79.90, missing TotalCharges=0
  - contract mix: {'Month-to-month': 1.0}
  - payment mix: {'Electronic check': 0.7146, 'Mailed check': 0.1389, 'Credit card (automatic)': 0.0859, 'Bank transfer (automatic)': 0.0606}
