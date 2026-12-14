# C8 Segment Performance

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Derived columns: `tenure_group` from the documented C6 transformation; `monthly_charges_band` by fixed bins.

- Contract=One year: n=1244, prevalence=0.107, precision=0.000, recall=0.000, F1=0.000, FNR=1.0
- Contract=Two year: n=1439, prevalence=0.030, precision=0.000, recall=0.000, F1=0.000, FNR=1.0
- InternetService=No: n=1287, prevalence=0.069, precision=0.000, recall=0.000, F1=0.000, FNR=1.0
- tenure_group=49-72: n=1891, prevalence=0.099, precision=0.600, recall=0.032, F1=0.061, FNR=0.9679144385026738
- monthly_charges_band=0-35: n=1462, prevalence=0.103, precision=0.549, recall=0.187, F1=0.279, FNR=0.8133333333333334
- PaymentMethod=Credit card (automatic): n=1290, prevalence=0.151, precision=0.585, recall=0.246, F1=0.347, FNR=0.7538461538461538
- tenure_group=25-48: n=1364, prevalence=0.199, precision=0.639, recall=0.254, F1=0.363, FNR=0.7463235294117647
- InternetService=DSL: n=2044, prevalence=0.188, precision=0.565, recall=0.294, F1=0.386, FNR=0.7064935064935065
- PaymentMethod=Bank transfer (automatic): n=1312, prevalence=0.169, precision=0.739, recall=0.306, F1=0.433, FNR=0.6936936936936937
- Dependents=Yes: n=1781, prevalence=0.154, precision=0.623, recall=0.332, F1=0.433, FNR=0.6678832116788321
- PaperlessBilling=No: n=2422, prevalence=0.160, precision=0.611, recall=0.341, F1=0.438, FNR=0.6589147286821705
- monthly_charges_band=35-70: n=1446, prevalence=0.240, precision=0.628, recall=0.395, F1=0.485, FNR=0.6051873198847262

Segment differences are descriptive associations, not causal or fairness findings.
