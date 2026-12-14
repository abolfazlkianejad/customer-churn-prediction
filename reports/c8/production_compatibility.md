# C8 Production Compatibility

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986 (train 4930 + validation 1056). Historical test rows 1057 are excluded from all C8 decisions and are not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Experimental bundle: `artifacts/c8/candidate_bundle/`. Candidate `c6_candidate`, threshold 0.33.

Verification: {'bundle_loaded': True, 'threshold': 0.33, 'health_status': 200, 'prediction_status': 200, 'n_labels': 3}

No historical test metrics were generated. Production artifacts were not modified.
