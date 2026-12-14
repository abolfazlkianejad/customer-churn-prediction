# C9 Threshold Optimization

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Threshold selection is separate from ranking optimization.

- f1: threshold=0.33, precision=0.5699, recall=0.7343, F1=0.6417
- precision: threshold=0.65, precision=0.7533, recall=0.2903, F1=0.4191
- recall: threshold=0.31, precision=0.5506, recall=0.7538, F1=0.6364
- equal: threshold=0.48, precision=0.6667, recall=0.5516, F1=0.6037
- fn_x4: threshold=0.21, precision=0.4866, recall=0.8671, F1=0.6234
- fp_x4: threshold=0.76, precision=0.8805, recall=0.1253, F1=0.2194
Nested threshold range: [0.29000000000000004, 0.38000000000000006, 0.33, 0.33, 0.37000000000000005]