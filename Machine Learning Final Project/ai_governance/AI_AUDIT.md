# AI Error Auditing ("Catch & Correct" Report — `AI_AUDIT.md`)

This log documents substantive methodological, statistical, and engineering flaws caught during Week 2 implementation, including root-cause analysis and verified fixes.

---

## Flaw 1 — Undocumented Non-Numeric String Column (`TLD`) in Numeric Feature Pipeline (Module M1/M3)
- **Caught By**: Joseph RAYAR
- **Flawed Assumption / Draft**: The initial Step 1 exclusion list flagged `FILENAME`, `URL`, `Domain`, and `Title` as non-numeric strings, assuming the remaining columns were all numeric and could be passed directly to `StandardScaler()`.
- **Root Cause**: Direct schema inspection (`df.select_dtypes(exclude='number')`) revealed a fifth string column, `TLD`, with `695` distinct values (e.g., `'com'`, `'org'`, `'net'`, `'ru'`). Passing it to `StandardScaler()` fails with a string-to-float conversion error, and encoding it prior to splitting would leak rare TLD frequencies.
- **Verified Fix**: Separated `CATEGORICAL_COLS = ["TLD"]` in `src/data_prep.py` and encapsulated `OneHotEncoder(handle_unknown="ignore", min_frequency=50)` inside a `ColumnTransformer` within the `scikit-learn` `Pipeline` (`src/baselines.py`), fitted strictly on training folds.

---

## Flaw 2 — `StratifiedGroupKFold(n_splits=20)` Scaling Bottleneck & Cross-Domain Leakage Risk (Module M1)
- **Caught By**: Joseph RAYAR
- **Flawed Draft**: Using standard `train_test_split` leaks domains (`5,526` domains have multiple URLs in PhiUSIIL), while calling `StratifiedGroupKFold(n_splits=20)` directly on `235,795` rows stalled for >120 seconds.
- **Root Cause**: PhiUSIIL contains `220,086` unique domains, and scikit-learn's `StratifiedGroupKFold` iterates in Python over all `n_groups * n_splits` combinations (~4.4M checks).
- **Verified Fix**: Replaced the split routine in `src/data_prep.py` (`make_group_aware_split` and `make_group_cv_folds`) with deterministic stratification at the unique-domain aggregate level (`random_state=42`), verified by explicit `isdisjoint()` assertions showing zero domain overlap across Train (`164,658`), Validation (`35,963`), and Test (`35,174`).

---

## Flaw 3 — Suspiciously Perfect Baseline (`PR-AUC = 0.9999–1.0000`) Caused by Structural Dataset Shortcuts (Module M2)
- **Caught By**: Dhruvi Mistry
- **Flawed Initial Signal**: Standard L2 Logistic Regression scored `PR-AUC = 0.99991` (URL-only) and `1.00000` (Full Tabular) on Validation—appearing unrealistically solved for a simple linear baseline. Additionally, `sns.kdeplot` silently skipped the Legitimate curve with `UserWarning: Dataset has 0 variance`.
- **Root Cause**: Training-split shortcut auditing (`src/eda_audit.py`) showed that **100.00%** of Legitimate URLs in PhiUSIIL have `URLSimilarityIndex == 100.0`, `IsHTTPS == 1`, and a `www.` prefix (vs. `41.67%` `www.` and `48.80%` `IsHTTPS` for Phishing). A linear model exploits this dataset construction artifact rather than learning robust phishing patterns.
- **Verified Fix**:
  1. Replaced the silent KDE failure in `src/eda_audit.py` with an explicit histogram + vertical zero-variance marker at `100.0`.
  2. Added an ablated `URL-Only (No URLSimilarityIndex)` baseline track in `src/baselines.py` to quantify performance without the primary dataset shortcut. On Validation, removing `URLSimilarityIndex` dropped PR-AUC from `0.99991` to `0.99866`, F1 from `0.99965` to `0.99509`, Recall@FPR<=1% from `0.99975` to `0.99473`, and increased Brier Score >12x (`0.00030` -> `0.00383`), motivating deeper Week 3 feature-selection and shortcut-resilient modeling.

---

## Flaw 4 — $O(n^3)$ Exact RBF-SVC & `LinearSVC(dual=True)` Bottleneck on 164k Rows (Module M3)
- **Caught By**: Joseph RAYAR
- **Flawed Draft**: Using exact `SVC(kernel='rbf')` or `Nystroem(n_components=300) + LinearSVC(dual=True)` stalled for >5 minutes during 5-fold CV tuning because $n_{\text{samples}} = 164,658 \gg n_{\text{features}}$.
- **Root Cause**: Exact kernel SVM scales as $O(n^2 \text{ to } n^3)$, while `dual=True` solves the optimization in the 131k-sample dual space rather than the 150-feature primal space; additionally, `KNeighborsClassifier(algorithm='auto')` traversed high-dimensional trees slowly.
- **Verified Fix**: Switched to `Nystroem(n_components=150) + LinearSVC(dual=False) + CalibratedClassifierCV(cv=3)` and `KNeighborsClassifier(algorithm='brute')` in `src/automl_v01.py`, cutting tuning runtime dramatically while preserving non-linear decision boundaries and calibrated probabilities.

---

## Flaw 5 — Silent `penalty='l1'` Fallback in `scikit-learn 1.9` & Redundant Nested Stacking CV (Modules M2 & M4)
- **Caught By**: Dhruvi Mistry
- **Flawed Draft**: Initial `LogisticRegression(penalty='l1', solver='liblinear')` emitted `UserWarning: Inconsistent values: penalty=l1 with l1_ratio=0.0`, while `StackingClassifier(cv=3)` inside `cross_val_predict(..., cv=5)` triggered 20 redundant full-pipeline fits per track.
- **Root Cause**: In `scikit-learn==1.9.1`, `penalty` is deprecated in favor of `l1_ratio`, and leaving `l1_ratio=0.0` causes Lasso feature selection to silently fall back toward L2 shrinkage. Meanwhile, nested stacking re-fit `LGBM`/`XGB`/`RF` repeatedly across identical folds.
- **Verified Fix**: Replaced `penalty='l1'` with `l1_ratio=1.0` in `src/feature_selection.py` for true L1 sparsity, and implemented direct domain-grouped OOF meta-learning over `[LR, RF, LGBM, XGB]` in `src/advanced_models.py` using the exact same `cv_folds`—eliminating redundant inner training while preserving strict fold isolation.
