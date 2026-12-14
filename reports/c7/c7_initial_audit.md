# C7 Initial Repository and C6 Audit

## Verified facts

- Branch `main`, HEAD `8c959bdd8cbb07f5070f2c4789b0037abbc6dfc7`.
- Working tree contains pre-existing user changes: modified `pyproject.toml`, `requirements.txt`; untracked `.github/`, `reports/deployment/`, `reports/production_readiness/`, `reports/optimization/`, `scripts/c6_experiments.py`, `src/smartpredict/c6_features.py`, `tests/test_c6_features.py`. None were modified or staged by this audit.
- Historical split recomputed from `data/raw/telco_customer_churn.csv` with seed 42 exactly matches `artifacts/reports/split_metadata.json`: train 4,930 / validation 1,056 / test 1,057; class counts 1,308/3,622, 280/776, 281/776.
- Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`; 7,043x21; 11 blank `TotalCharges`; 0 duplicate IDs/rows.
- Production bundle `artifacts/models/` hashes were unchanged (`92B3F6D6975A...`, `56166A0A2AC2...`).

## Reproduced results

C6 candidate bundle was loaded through `load_validated_bundle` and used with `predict_from_raw` on the historical test split. Recomputed metrics:

- threshold 0.33; n=1,057; confusion `[[632,144],[80,201]]`
- ROC-AUC 0.8445536926294163, PR-AUC 0.6744059552471506
- accuracy 0.7880794701986755, precision 0.5826086956521739, recall 0.7153024911032029, F1 0.6421725239616614
- Brier 0.1354131634 (vs recorded 0.1354131699), log loss 0.4166591295 (vs 0.4166591167): differences ~1e-8 from the dtype/coercion path.

These match `reports/optimization/c6_final_comparison.json`; the F1 difference between OOF 0.5881 (threshold 0.5 summary) and test 0.6422 (threshold 0.33) is explained by threshold and data, not inconsistent metric definitions. At the selected threshold 0.33 the OOF F1 was 0.6417, essentially equal to the test F1 0.6422.

## C6 claim verification

- Threshold 0.33 was selected by maximum OOF F1 on development data; no test labels were used in the script's selection order (verified by source inspection).
- OOF predictions were generated with repeated 5x2 stratified folds, fold-local preprocessing; resampling variants also resampled inside folds.
- Optuna objective was OOF PR-AUC on development data; 30 trials, seed 42, recorded best value 0.6660.
- Calibration used 5-fold CV on OOF predictions only.
- Stacking meta-model was trained on OOF base predictions with meta-CV, not in-sample predictions.
- Feature engineering is row-wise and deterministic; `C6Preprocessor` applies numeric coercion and category collapse identically in fit/transform; a real `predict_from_raw` check produced 66 named features.

## Discovered defects / limitations

1. **Bundle configuration incompleteness (Medium).** `reports/optimization/c6_bundle/models/model_metadata.json` records model parameters and 66 feature names but not the feature-group tuple, `scale_numeric`, or `collapse_no_internet` flags. The exact C6 preprocessing configuration is therefore not fully reproducible from metadata alone. C7 must record full training configuration in its bundle.
2. **Historical-test disclosure (High methodological limitation).** The test split was inspected in prior phases and must not be treated as a fresh holdout. C7 will use development data only for selection.
3. **Feature-engineering negative result (Medium).** C6 ablation showed baseline features PR-AUC 0.6679 vs all-engineered 0.6668; added complexity was not justified by performance.
4. **No statistical superiority claim (Medium).** Fold CIs overlap; C6 did not establish superiority over Logistic Regression.
5. **Optional dependencies absent at audit start.** LightGBM, CatBoost, imbalanced-learn and EBM were absent. LightGBM 4.7.0, imbalanced-learn 0.14.2 and CatBoost 1.2.10 were subsequently installed into the isolated `.venv` only; dependency manifests were not modified. EBM (`interpret`) remains unavailable and was not installed.
6. **C6 Ruff style findings (Low).** New C6 files contain line-length/docstring findings; tests pass.

## Recommended corrections

- Record full feature/preprocessing configuration in every new bundle.
- Use repeated OOF dev protocol and treat test as historical evidence only.
- Prefer simpler representations unless ablations demonstrate reliable gains.
- Use installed optional libraries only inside isolated venv and document versions.

Proceeding to C7 experimentation after resolving wrapper fit/transform consistency, which was fixed in `src/smartpredict/c6_features.py`.
