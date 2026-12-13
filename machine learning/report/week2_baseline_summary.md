# Week 2 Baseline Evaluation Summary

Note: Held-out Test set (15%) remains untouched until final Week 4 evaluation.

| model | feature_set | split | pr_auc | f1_phishing | recall_at_fpr_1pct | roc_auc | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy Majority-Class | N/A | Train 5-Fold CV | 0.42673 | 0.0 | 0.0 | 0.5 | 0.42673 | 0.57327 |
| Dummy Majority-Class | N/A | Validation | 0.43759 | 0.0 | 0.0 | 0.5 | 0.43759 | 0.56241 |
| Domain Heuristic (HTTPS/IP) | URL Rule | Train (Direct) | 0.72291 | 0.68131 | 0.51665 | 0.75833 | 0.20626 | 0.79374 |
| Domain Heuristic (HTTPS/IP) | URL Rule | Validation | 0.7078 | 0.64907 | 0.48046 | 0.74023 | 0.22734 | 0.77266 |
| L2 Logistic Regression | URL-Only (22 numeric) | Train 5-Fold CV | 0.99995 | 0.99965 | 0.99986 | 0.99993 | 0.00025 | 0.9997 |
| L2 Logistic Regression | URL-Only (22 numeric) | Validation | 0.99991 | 0.99965 | 0.99975 | 0.99987 | 0.0003 | 0.99969 |
| L2 Logistic Regression | URL-Only (No URLSimilarityIndex, 21 num) | Train 5-Fold CV | 0.99869 | 0.99545 | 0.99442 | 0.99839 | 0.00355 | 0.99613 |
| L2 Logistic Regression | URL-Only (No URLSimilarityIndex, 21 num) | Validation | 0.99866 | 0.99509 | 0.99473 | 0.99822 | 0.00383 | 0.99572 |
| L2 Logistic Regression | Full Tabular (50 num + TLD) | Train 5-Fold CV | 1.0 | 0.99988 | 0.99999 | 1.0 | 9e-05 | 0.9999 |
| L2 Logistic Regression | Full Tabular (50 num + TLD) | Validation | 1.0 | 0.99984 | 1.0 | 1.0 | 0.0001 | 0.99986 |
