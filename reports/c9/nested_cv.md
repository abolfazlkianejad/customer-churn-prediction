# C9 Nested Cross-Validation

Dataset SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Development rows 5986; historical test rows 1057 excluded from all C9 decisions and not a fresh holdout. Seed 42; repeated stratified 5-fold CV x 2.

Outer 5-fold, inner 3-fold. Inner loop tuned model family, feature groups, hyperparameters and threshold using only outer training rows; outer validation folds were untouched.

- Fold 0: selected=c6_candidate, threshold=0.29, inner scores={'production_equivalent': 0.6546592077999391, 'c6_candidate': 0.6620318641848622, 'c7_candidate': 0.6596664221320809, 'c9_optimized': 0.6608211171263554}, outer ROC-AUC=0.8576, outer PR-AUC=0.6727
- Fold 1: selected=c6_candidate, threshold=0.38, inner scores={'production_equivalent': 0.6583277581346341, 'c6_candidate': 0.6632656340460326, 'c7_candidate': 0.6557169065101899, 'c9_optimized': 0.6626759605005289}, outer ROC-AUC=0.8503, outer PR-AUC=0.6592
- Fold 2: selected=c6_candidate, threshold=0.33, inner scores={'production_equivalent': 0.658422526811788, 'c6_candidate': 0.6707714881811038, 'c7_candidate': 0.6641338503047755, 'c9_optimized': 0.6680312696783596}, outer ROC-AUC=0.8520, outer PR-AUC=0.6668
- Fold 3: selected=c6_candidate, threshold=0.33, inner scores={'production_equivalent': 0.6478648123005819, 'c6_candidate': 0.6579387467881561, 'c7_candidate': 0.6577394657523721, 'c9_optimized': 0.6535843693088709}, outer ROC-AUC=0.8531, outer PR-AUC=0.6941
- Fold 4: selected=c6_candidate, threshold=0.37, inner scores={'production_equivalent': 0.660000194845425, 'c6_candidate': 0.671582990393172, 'c7_candidate': 0.6666924875519238, 'c9_optimized': 0.6641894447942593}, outer ROC-AUC=0.8397, outer PR-AUC=0.6517