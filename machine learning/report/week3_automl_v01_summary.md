# Week 3 AutoML v0.1 Benchmark Results

Note: Tuned via 5-fold domain-grouped CV on Train (164,658 rows) and evaluated on Validation (35,963 rows). Test split remains locked.

| model | feature_set | split | pr_auc | f1_phishing | recall_at_fpr_1pct | roc_auc | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.9976 | 0.99337 | 0.99122 | 0.99732 | 0.00516 | 0.99436 |
| Decision Tree (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99731 | 0.99281 | 0.9906 | 0.99748 | 0.00567 | 0.99374 |
| k-NN (Distance-Weighted) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.9971 | 0.99534 | 0.99441 | 0.99742 | 0.00361 | 0.99603 |
| k-NN (Distance-Weighted) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99745 | 0.99519 | 0.99434 | 0.99763 | 0.00371 | 0.9958 |
| Nystroem RBF-SVM (Calibrated) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.99888 | 0.99628 | 0.99631 | 0.99853 | 0.00288 | 0.99683 |
| Nystroem RBF-SVM (Calibrated) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99896 | 0.99627 | 0.9967 | 0.99861 | 0.00296 | 0.99675 |
| Random Forest (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.99905 | 0.99608 | 0.99562 | 0.99884 | 0.00329 | 0.99666 |
| Random Forest (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99907 | 0.99605 | 0.99593 | 0.99878 | 0.00338 | 0.99655 |
| Decision Tree (Tuned) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99991 | 0.99992 | 0.99984 | 0.99992 | 8e-05 | 0.99993 |
| Decision Tree (Tuned) | URL-Only (22 numeric) | Validation | 0.99982 | 0.99984 | 0.99968 | 0.99984 | 0.00015 | 0.99986 |
| k-NN (Distance-Weighted) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99969 | 0.99884 | 0.99946 | 0.99973 | 0.00072 | 0.99901 |
| k-NN (Distance-Weighted) | URL-Only (22 numeric) | Validation | 0.99961 | 0.99901 | 0.9993 | 0.99965 | 0.00078 | 0.99914 |
| Nystroem RBF-SVM (Calibrated) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99995 | 0.99953 | 0.99989 | 0.99994 | 0.00034 | 0.9996 |
| Nystroem RBF-SVM (Calibrated) | URL-Only (22 numeric) | Validation | 0.99994 | 0.99956 | 0.99981 | 0.99993 | 0.00035 | 0.99961 |
| Random Forest (Tuned) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99997 | 0.99992 | 0.9999 | 0.99995 | 0.00012 | 0.99993 |
| Random Forest (Tuned) | URL-Only (22 numeric) | Validation | 0.99994 | 0.99984 | 0.99981 | 0.99992 | 0.00019 | 0.99986 |
| Decision Tree (Tuned) | Full Tabular (50 num + TLD) | Train 5-Fold CV | 0.99998 | 0.99999 | 0.99997 | 0.99999 | 1e-05 | 0.99999 |
| Decision Tree (Tuned) | Full Tabular (50 num + TLD) | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| Nystroem RBF-SVM (Calibrated) | Full Tabular (50 num + TLD) | Train 5-Fold CV | 0.99996 | 0.99664 | 0.99996 | 0.99996 | 0.00204 | 0.99713 |
| Nystroem RBF-SVM (Calibrated) | Full Tabular (50 num + TLD) | Validation | 1.0 | 0.99753 | 1.0 | 1.0 | 0.0016 | 0.99783 |
| Random Forest (Tuned) | Full Tabular (50 num + TLD) | Train 5-Fold CV | 1.0 | 0.99997 | 1.0 | 1.0 | 0.00021 | 0.99998 |
| Random Forest (Tuned) | Full Tabular (50 num + TLD) | Validation | 1.0 | 0.99997 | 1.0 | 1.0 | 0.00022 | 0.99997 |
