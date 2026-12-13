# Prompt Engineering & Guardrails Log (`PROMPT_LOG.md`)

This log documents high-stakes prompt interactions showing how LLM assistance was constrained with explicit schemas, leakage boundaries, statistical assumptions, and fallback procedures (Ruta et al., 2025).

---

## Entry 1 — Leakage-Free Group-Aware Data Splitting & Schema Enforcement (Module M1)
- **Author**: Joseph RAYAR
- **Stage**: Week 2 — Data Preparation (`src/data_prep.py`)
- **Bare Prompt (Avoided)**: *"Write code to load the PhiUSIIL dataset and split it into train, validation, and test sets."*
- **Constrained Prompt Used**:
  > *"Load the PhiUSIIL Phishing URL CSV (`235,795` rows, `56` columns). Remap `label` from `{1: Legit, 0: Phishing}` to `{1: Phishing, 0: Legit}`. Exclude `FILENAME`, `URL`, `Domain`, and `Title` from model features, and keep `TLD` separate as a categorical string column. Build a deterministic 70% / 15% / 15% split (`random_state=42`) grouped strictly by registered `Domain` and stratified by domain majority label. Include explicit `assert` checks proving zero domain intersection across Train, Validation, and Test. If `StratifiedGroupKFold` scales poorly over 220k unique domains, fall back to stratified splitting on domain-level aggregates."*
- **Guardrail Impact**: Prevented multi-URL domain leakage across splits (`5,526` domains appear multiple times) and avoided crashing `StandardScaler` on string columns.

---

## Entry 2 — Training-Only EDA & Structural Shortcut-Bias Audit (Module M2)
- **Author**: Dhruvi Mistry
- **Stage**: Week 2 — Exploratory Data Analysis (`src/eda_audit.py`)
- **Bare Prompt (Avoided)**: *"Do EDA and plot correlations for the phishing dataset."*
- **Constrained Prompt Used**:
  > *"Run all correlation matrices, collinearity checks (`|r| > 0.85`), and structural shortcut audits (`www.` prefix rate, `IsHTTPS == 1` rate, `URLSimilarityIndex` distribution) strictly on `df_train` after the group-aware split—never on the full dataset or test set. Check for zero-variance distributions per class before calling density estimators, and export summary statistics to `report/week2_eda_summary.json`."*
- **Guardrail Impact**: Prevented validation/test statistics from leaking into feature analysis and surfaced that 100% of legitimate URLs in PhiUSIIL share `URLSimilarityIndex = 100.0`, `IsHTTPS = 1`, and `www.` prefix.

---

## Entry 3 — Pipeline-Encapsulated Baselines & Security Metrics (Module M3)
- **Author**: Joseph RAYAR
- **Stage**: Week 2 — Baseline Evaluation (`src/baselines.py`)
- **Bare Prompt (Avoided)**: *"Train Logistic Regression on the phishing dataset and print accuracy."*
- **Constrained Prompt Used**:
  > *"Implement three baselines: (1) `DummyClassifier(strategy='most_frequent')`, (2) Domain heuristic `(IsHTTPS == 0) | (IsDomainIP == 1)`, and (3) L2-regularized `LogisticRegression` inside a `scikit-learn` `ColumnTransformer` + `Pipeline` (`StandardScaler` on numeric features, `OneHotEncoder(handle_unknown='ignore', min_frequency=50)` on `TLD`). Fit only inside 5-fold domain-grouped CV on `df_train` and evaluate on `df_val` (leaving `df_test` untouched). Report PR-AUC, F1 (Phishing=1), Recall at `FPR <= 1%`, ROC-AUC, Brier Score, and Accuracy, plus a shortcut-ablation run excluding `URLSimilarityIndex`."*
- **Guardrail Impact**: Eliminated scaler/encoder leakage across CV folds and exposed both the inadequacy of accuracy (57.33% on Dummy with 0.00 recall) and the sensitivity of Logistic Regression to the `URLSimilarityIndex` shortcut.

---

## Entry 4 — AutoML v0.1 Benchmark & Scalable Kernel SVM Constraints (Module M3)
- **Author**: Joseph RAYAR
- **Stage**: Week 3 — AutoML v0.1 (`src/automl_v01.py`)
- **Bare Prompt (Avoided)**: *"Run GridSearchCV on DecisionTree, KNN, RBF SVM, and RandomForest."*
- **Constrained Prompt Used**:
  > *"Benchmark `DecisionTreeClassifier`, `KNeighborsClassifier` (on numeric tracks with `algorithm='brute'`), calibrated RBF-SVM (`Nystroem` kernel approximation + primal `LinearSVC(dual=False)` + Platt scaling), and `RandomForestClassifier` inside leakage-free `Pipeline` objects. Tune hyperparameters strictly via our 5-fold domain-grouped CV (`make_group_cv_folds`) optimizing `PR-AUC`, never touching `df_val` or `df_test` during tuning."*
- **Guardrail Impact**: Prevented hyperparameter overfitting to validation data and avoided $O(n^3)$ exact RBF-SVC memory/time blowup on `164,658` training rows.

---

## Entry 5 — Train-Only Feature Selection, Stacking & Deep Tabular ResNet (Modules M2 & M4)
- **Author**: Dhruvi Mistry
- **Stage**: Week 3 — Feature Selection & Advanced Models (`src/feature_selection.py`, `src/advanced_models.py`)
- **Bare Prompt (Avoided)**: *"Select the top features on the dataset and train LightGBM, XGBoost, and a neural network."*
- **Constrained Prompt Used**:
  > *"Run Filter (`mutual_info_classif` + redundancy-aware mRMR), Wrapper (`RFE`), and Embedded (`l1_ratio=1.0` Lasso + RandomForest importance) strictly on `df_train`. Next, train `LGBMClassifier`, GPU-accelerated `XGBClassifier(tree_method='hist', device='cuda')`, a domain-grouped OOF `StackingClassifier` meta-learner, and an out-of-course `TabularResNet` (Gorishniy et al., 2021) using fold-safe preprocessing and internal domain-grouped early stopping so `df_val` remains strictly unbiased and `df_test` remains locked."*
- **Guardrail Impact**: Enforced strict zero-leakage feature selection and prevented validation leakage during neural-network early stopping.

---

## Entry 6 — Held-Out Test Evaluation, 95% Bootstrap CIs & TreeSHAP Interpretability (Modules M1, M3 & M4)
- **Authors**: Joseph RAYAR & Dhruvi Mistry
- **Stage**: Week 4 — Final Evaluation, Error Analysis & Explainability (`src/week4_final_eval.py`)
- **Bare Prompt (Avoided)**: *"Evaluate the models on the test set and plot SHAP values."*
- **Constrained Prompt Used**:
  > *"Unlock the held-out domain-grouped Test set (`35,174` URLs) for a single final evaluation across all models trained strictly on `df_train` (using `df_val` only for `TabularResNet` early stopping, never `df_test`). Compute 1,000-resample 95% bootstrap confidence intervals for PR-AUC, F1 (Phishing), Recall at `FPR <= 1%`, ROC-AUC, and Brier Score. Run quantitative False Positive / False Negative profiling on the shortcut-ablated URL-Only track, and compute exact `shap.TreeExplainer` attributions on a stratified `2,000`-row Test subset using fitted `ColumnTransformer` feature names."*
- **Guardrail Impact**: Enforced strict test-set isolation until final evaluation, quantified statistical uncertainty via bootstrap CIs, and generated domain-meaningful SHAP threat rankings for SOC analysts.
