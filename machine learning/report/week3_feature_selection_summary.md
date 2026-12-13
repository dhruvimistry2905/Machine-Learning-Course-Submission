# Week 3 Feature Selection Evaluation (Filter, Wrapper, Embedded)

Note: Feature selection performed strictly on df_train; evaluated with RandomForest (120 trees, max_depth=16).

| track | selector | n_features | split | pr_auc | f1_phishing | recall_at_fpr_1pct | roc_auc | brier_score | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| URL-Only (No URLSimilarityIndex) | All Numeric | 21 | Train 5-Fold CV | 0.99905 | 0.99612 | 0.99556 | 0.99885 | 0.00328 | 0.9967 |
| URL-Only (No URLSimilarityIndex) | All Numeric | 21 | Validation | 0.99905 | 0.99621 | 0.99587 | 0.9987 | 0.00338 | 0.99669 |
| URL-Only (No URLSimilarityIndex) | Filter_MI | 12 | Train 5-Fold CV | 0.99901 | 0.996 | 0.99582 | 0.99876 | 0.00315 | 0.9966 |
| URL-Only (No URLSimilarityIndex) | Filter_MI | 12 | Validation | 0.99906 | 0.99592 | 0.99587 | 0.99876 | 0.00323 | 0.99644 |
| URL-Only (No URLSimilarityIndex) | Filter_mRMR | 12 | Train 5-Fold CV | 0.99873 | 0.99588 | 0.99516 | 0.99842 | 0.00332 | 0.99649 |
| URL-Only (No URLSimilarityIndex) | Filter_mRMR | 12 | Validation | 0.99882 | 0.99589 | 0.9953 | 0.99849 | 0.00343 | 0.99641 |
| URL-Only (No URLSimilarityIndex) | Wrapper_RFE | 12 | Train 5-Fold CV | 0.99878 | 0.99582 | 0.99572 | 0.99841 | 0.00331 | 0.99644 |
| URL-Only (No URLSimilarityIndex) | Wrapper_RFE | 12 | Validation | 0.99882 | 0.99554 | 0.99612 | 0.99841 | 0.00334 | 0.99611 |
| URL-Only (No URLSimilarityIndex) | Embedded_L1 | 12 | Train 5-Fold CV | 0.9988 | 0.99606 | 0.99553 | 0.99845 | 0.00314 | 0.99665 |
| URL-Only (No URLSimilarityIndex) | Embedded_L1 | 12 | Validation | 0.99884 | 0.99589 | 0.99631 | 0.9984 | 0.00318 | 0.99641 |
| URL-Only (No URLSimilarityIndex) | Embedded_RF | 12 | Train 5-Fold CV | 0.99903 | 0.99618 | 0.99587 | 0.99879 | 0.00299 | 0.99674 |
| URL-Only (No URLSimilarityIndex) | Embedded_RF | 12 | Validation | 0.99919 | 0.99618 | 0.99651 | 0.99897 | 0.00301 | 0.99666 |
| URL-Only (No URLSimilarityIndex) | Consensus_TopK | 12 | Train 5-Fold CV | 0.99883 | 0.99605 | 0.99563 | 0.99849 | 0.00313 | 0.99664 |
| URL-Only (No URLSimilarityIndex) | Consensus_TopK | 12 | Validation | 0.99892 | 0.99605 | 0.996 | 0.99852 | 0.00316 | 0.99655 |
| Full Numeric (50 feats) | All Numeric | 50 | Train 5-Fold CV | 1.0 | 0.99996 | 1.0 | 1.0 | 9e-05 | 0.99997 |
| Full Numeric (50 feats) | All Numeric | 50 | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 9e-05 | 1.0 |
| Full Numeric (50 feats) | Filter_MI | 20 | Train 5-Fold CV | 1.0 | 0.99996 | 1.0 | 1.0 | 6e-05 | 0.99997 |
| Full Numeric (50 feats) | Filter_MI | 20 | Validation | 1.0 | 0.99997 | 1.0 | 1.0 | 5e-05 | 0.99997 |
| Full Numeric (50 feats) | Filter_mRMR | 20 | Train 5-Fold CV | 1.0 | 0.99996 | 1.0 | 1.0 | 6e-05 | 0.99997 |
| Full Numeric (50 feats) | Filter_mRMR | 20 | Validation | 1.0 | 0.99997 | 1.0 | 1.0 | 5e-05 | 0.99997 |
| Full Numeric (50 feats) | Wrapper_RFE | 20 | Train 5-Fold CV | 1.0 | 0.99996 | 1.0 | 1.0 | 6e-05 | 0.99997 |
| Full Numeric (50 feats) | Wrapper_RFE | 20 | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 4e-05 | 1.0 |
| Full Numeric (50 feats) | Embedded_L1 | 20 | Train 5-Fold CV | 1.0 | 0.99996 | 1.0 | 1.0 | 6e-05 | 0.99997 |
| Full Numeric (50 feats) | Embedded_L1 | 20 | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 5e-05 | 1.0 |
| Full Numeric (50 feats) | Embedded_RF | 20 | Train 5-Fold CV | 1.0 | 0.99996 | 1.0 | 1.0 | 6e-05 | 0.99996 |
| Full Numeric (50 feats) | Embedded_RF | 20 | Validation | 1.0 | 1.0 | 1.0 | 1.0 | 5e-05 | 1.0 |
| Full Numeric (50 feats) | Consensus_TopK | 20 | Train 5-Fold CV | 1.0 | 0.99998 | 1.0 | 1.0 | 5e-05 | 0.99998 |
| Full Numeric (50 feats) | Consensus_TopK | 20 | Validation | 1.0 | 0.99997 | 1.0 | 1.0 | 5e-05 | 0.99997 |
