# C9 Limitations

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

- Adaptive selection risk from repeated use of the development partition.
- Historical test split previously inspected and excluded from all C9 decisions.
- No external independent dataset.
- Nested CV uses one 5-fold outer protocol with a 12-trial inner search budget due compute limits.
- Threshold cost scenarios are hypothetical, not measured economics.
- No production deployment or monitoring evidence is claimed.