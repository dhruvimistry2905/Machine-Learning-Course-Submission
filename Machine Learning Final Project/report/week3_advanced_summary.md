# Week 3 Advanced Models, Ensemble & Deep Tabular Results

Note: All models evaluated via 5-fold domain-grouped CV and Validation (35,963 rows). Test split remains locked.

| model | feature_set | split | pr_auc | f1_phishing | recall_at_fpr_1pct | roc_auc | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.999 | 0.9968 | 0.99597 | 0.99879 | 0.00246 | 0.99728 |
| LightGBM (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99902 | 0.99675 | 0.99638 | 0.99872 | 0.00247 | 0.99716 |
| XGBoost (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.99907 | 0.99675 | 0.99599 | 0.99888 | 0.00253 | 0.99724 |
| XGBoost (Tuned) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99909 | 0.99688 | 0.99631 | 0.99879 | 0.00254 | 0.99727 |
| Stacking Ensemble (LR+RF+LGBM+XGB) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.99902 | 0.99676 | 0.99607 | 0.99872 | 0.00257 | 0.99724 |
| Stacking Ensemble (LR+RF+LGBM+XGB) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99913 | 0.99682 | 0.99663 | 0.99885 | 0.00258 | 0.99722 |
| TabularResNet (Deep Learning) | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.99884 | 0.99664 | 0.99506 | 0.99858 | 0.00273 | 0.99714 |
| TabularResNet (Deep Learning) | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99874 | 0.9963 | 0.99511 | 0.99832 | 0.00293 | 0.99677 |
| LightGBM (Tuned) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99997 | 0.99992 | 0.99987 | 0.99996 | 7e-05 | 0.99993 |
| LightGBM (Tuned) | URL-Only (22 numeric) | Validation | 0.99993 | 0.99984 | 0.99968 | 0.99991 | 0.00014 | 0.99986 |
| XGBoost (Tuned) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99996 | 0.99992 | 0.99987 | 0.99996 | 7e-05 | 0.99993 |
| XGBoost (Tuned) | URL-Only (22 numeric) | Validation | 0.9999 | 0.99984 | 0.99968 | 0.99986 | 0.00014 | 0.99986 |
| Stacking Ensemble (LR+RF+LGBM+XGB) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99995 | 0.99992 | 0.99987 | 0.99992 | 7e-05 | 0.99993 |
| Stacking Ensemble (LR+RF+LGBM+XGB) | URL-Only (22 numeric) | Validation | 0.99994 | 0.99984 | 0.99975 | 0.99991 | 0.00014 | 0.99986 |
| TabularResNet (Deep Learning) | URL-Only (22 numeric) | Train 5-Fold CV | 0.99996 | 0.99982 | 0.99987 | 0.99995 | 0.00014 | 0.99985 |
| TabularResNet (Deep Learning) | URL-Only (22 numeric) | Validation | 0.99994 | 0.99978 | 0.99975 | 0.99993 | 0.0002 | 0.99981 |
| LightGBM (Tuned) | Full Tabular (50 num + TLD) | Train 5-Fold CV | 1.0 | 0.99999 | 1.0 | 1.0 | 1e-05 | 0.99999 |
| LightGBM (Tuned) | Full Tabular (50 num + TLD) | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| XGBoost (Tuned) | Full Tabular (50 num + TLD) | Train 5-Fold CV | 1.0 | 0.99997 | 1.0 | 1.0 | 2e-05 | 0.99998 |
| XGBoost (Tuned) | Full Tabular (50 num + TLD) | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| Stacking Ensemble (LR+RF+LGBM+XGB) | Full Tabular (50 num + TLD) | Train 5-Fold CV | 1.0 | 0.99999 | 1.0 | 1.0 | 1e-05 | 0.99999 |
| Stacking Ensemble (LR+RF+LGBM+XGB) | Full Tabular (50 num + TLD) | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| TabularResNet (Deep Learning) | Full Tabular (50 num + TLD) | Train 5-Fold CV | 1.0 | 0.99993 | 0.99999 | 1.0 | 5e-05 | 0.99994 |
| TabularResNet (Deep Learning) | Full Tabular (50 num + TLD) | Validation | 1.0 | 0.99994 | 1.0 | 1.0 | 5e-05 | 0.99994 |
