# C9 Segment Analysis

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Segments were evaluated at 0.50, 0.33 and the C9 F1-optimal threshold.

- Contract=Month-to-month: n=3303, prevalence=0.427, F1@0.5=0.629, F1@0.33=0.676, F1@opt=0.676
- Contract=One year: n=1244, prevalence=0.107, F1@0.5=0.000, F1@0.33=0.053, F1@opt=0.053
- Contract=Two year: n=1439, prevalence=0.030, F1@0.5=0.000, F1@0.33=0.000, F1@opt=0.000
- InternetService=DSL: n=2044, prevalence=0.188, F1@0.5=0.386, F1@0.33=0.520, F1@opt=0.520
- InternetService=Fiber optic: n=2655, prevalence=0.420, F1@0.5=0.669, F1@0.33=0.693, F1@opt=0.693
- InternetService=No: n=1287, prevalence=0.069, F1@0.5=0.000, F1@0.33=0.353, F1@opt=0.353
- tenure_group=0-6: n=1252, prevalence=0.527, F1@0.5=0.722, F1@0.33=0.754, F1@opt=0.754
- tenure_group=13-24: n=867, prevalence=0.277, F1@0.5=0.521, F1@0.33=0.616, F1@opt=0.616
- tenure_group=25-48: n=1364, prevalence=0.199, F1@0.5=0.363, F1@0.33=0.486, F1@opt=0.486
- tenure_group=49-72: n=1891, prevalence=0.099, F1@0.5=0.061, F1@0.33=0.335, F1@opt=0.335
- tenure_group=7-12: n=612, prevalence=0.374, F1@0.5=0.667, F1@0.33=0.692, F1@opt=0.692
- monthly_charges_band=0-35: n=1462, prevalence=0.103, F1@0.5=0.279, F1@0.33=0.488, F1@opt=0.488
- monthly_charges_band=35-70: n=1446, prevalence=0.240, F1@0.5=0.485, F1@0.33=0.576, F1@opt=0.576
- monthly_charges_band=70-90: n=1571, prevalence=0.377, F1@0.5=0.685, F1@0.33=0.705, F1@opt=0.705
- monthly_charges_band=90+: n=1507, prevalence=0.330, F1@0.5=0.599, F1@0.33=0.644, F1@opt=0.644