<img src="figures/esilv_logo.png" alt="ESILV Logo" width="72" />

# Week 3 Deliverable Report — Model Development and Experiments

**ESILV A4 (CCC2) · Machine Learning Project (2026–2027)**  
**Project Title**: Automated Phishing URL & Malicious Domain Detection Using Lexical, Structural, and Webpage Telemetry Features  
**Authors**: Joseph RAYAR (Modules M1 & M3) and Dhruvi Mistry (Modules M2 & M4)  
**Specialization**: Cybersecurity & Cloud Computing (CCC2)  
**GitHub Repository**: [github.com/Joseph-RAYAR/machine-learning-project](https://github.com/Joseph-RAYAR/machine-learning-project)

---

## Executive Summary

This report presents the **Week 3 Milestone Deliverables (Model Development and Experiments — 30% weight)**. Building on our Week 2 leakage-free baseline pipeline, we systematically progressed through four experimental stages: (1) **AutoML v0.1** tuning standard course models (Decision Tree, distance-weighted k-NN, calibrated RBF-approximated SVM, and Random Forest), (2) **Filter, Wrapper, and Embedded feature selection** to eliminate redundant features, (3) **Gradient Boosted Decision Trees (`LightGBM` and `XGBoost`) plus a domain-grouped `Stacking Ensemble`**, and (4) an **out-of-course Deep Learning architecture (`TabularResNet`, Gorishniy et al., NeurIPS 2021)**.

Because our Week 2 audit discovered that `100%` of legitimate URLs in PhiUSIIL share `URLSimilarityIndex = 100.0`, evaluating models solely on unfiltered features causes most algorithms to saturate near `1.000`. To measure genuine generalization rather than shortcut memorization, we benchmarked every model family across three tracks—highlighting the **Shortcut-Ablated URL-Only (`21` numeric features)** stress test alongside **URL-Only (`22` numeric)** and **Full Tabular (`50` numeric + `TLD`)**. On the shortcut-ablated track, our **Stacking Ensemble** and **LightGBM / XGBoost** models outperformed all Week 2 baselines and AutoML v0.1 models, reaching **Validation PR-AUC = `0.99913`**, **F1 = `0.99688`**, **Recall @ FPR ≤ 1% = `0.99663`**, and cutting **Brier calibration error by `35.5%`** (`0.00383 → 0.00247`) compared to Logistic Regression.

---

## 1. Limitations of Week 2 Baseline & Experimental Methodology

### 1.1 Why We Needed Week 3 Models
Our Week 2 L2-Regularized Logistic Regression baseline had three clear limitations:
1. **Linear Decision Boundary**: Logistic Regression cannot natively model non-linear interactions between lexical cues (for example, how short domain lengths interact with high digit ratios or missing HTTPS).
2. **Feature Collinearity**: Week 2 EDA revealed strong collinearity (`URLLength` vs. `NoOfLettersInURL`, $r = 0.9731$; `DomainTitleMatchScore` vs. `URLTitleMatchScore`, $r = 0.9659$), which destabilizes linear weights and obscures true threat indicators.
3. **Sensitivity to Dataset Shortcuts**: When `URLSimilarityIndex` was ablated, Logistic Regression's Validation Brier error rose over `12×` (`0.00030 → 0.00383`), proving that non-linear, ensemble, and feature-selected models were needed to handle harder boundary cases.

### 1.2 Leakage-Free Experimental Protocol
Every Week 3 experiment obeyed the exact splitting boundaries established in Week 2 (`random_state = 42`):
- **Training & Tuning (`164,658` URLs)**: All hyperparameter selection, feature rankings, scaling/encoding (`ColumnTransformer`), OOF stacking meta-learning, and neural-network early stopping used strictly the **5-fold domain-grouped CV (`make_group_cv_folds`)** inside `df_train`.
- **Validation (`35,963` URLs)**: Used exclusively to compare model families fairly across identical unseen domains.
- **Test (`35,174` URLs)**: Remains completely untouched until final Week 4 evaluation.

---

## 2. AutoML Pipeline (v0.1) & Hyperparameter Tuning (`src/automl_v01.py`)

In AutoML v0.1, we benchmarked four standard supervised learning families inside leakage-free `scikit-learn` pipelines, tuning hyperparameters on 5-fold domain-grouped CV optimizing **PR-AUC**:

1. **Decision Tree (Tuned)**: Captures non-linear axis-aligned splits without scaling; tuned `max_depth` and `min_samples_leaf` (best: `depth=8, leaf=20` on ablated URL-Only; `depth=20, leaf=5` on URL-Only and Full Tabular).
2. **k-NN (Distance-Weighted)**: Non-parametric local similarity classifier using `StandardScaler` and Euclidean distance (`algorithm="brute"` BLAS acceleration; best: `k=15`). Excluded from the high-dimensional one-hot `Full Tabular` track where `TLD` sparsity degrades Euclidean distances.
3. **Calibrated RBF-SVM (`Nystroem` + Primal `LinearSVC` + Platt Scaling)**: Exact kernel `SVC(kernel="rbf")` scales as $O(n^3)$ on `164,658` rows. To preserve a non-linear RBF boundary in $O(n)$ time, we used `Nystroem(n_components=150)` kernel approximation followed by primal `LinearSVC(dual=False)` and 3-fold sigmoid probability calibration (best: `gamma=0.05, C=3.0` on URL tracks; `gamma=0.02, C=1.0` on Full Tabular).
4. **Random Forest (Tuned)**: Bagged ensemble of decorrelated trees reducing single-tree variance (best: `150` trees, `max_depth=16, leaf=3` on ablated URL-Only and Full Tabular; `max_depth=None, leaf=2` on URL-Only).

**Result**: On the shortcut-ablated URL-Only stress test, **Nystroem RBF-SVM** (`F1 = 0.99627`, `Rec@1%FPR = 0.99670`, `Brier = 0.00296`) and **Random Forest** (`PR-AUC = 0.99907`, `F1 = 0.99605`) decisively outperformed Week 2 Logistic Regression (`F1 = 0.99509`, `Brier = 0.00383`) and single Decision Trees (`F1 = 0.99281`, `Brier = 0.00567`).

---

## 3. Filter, Wrapper & Embedded Feature Selection (`src/feature_selection.py`)

To reduce redundancy and identify compact, SOC-interpretable phishing indicators, we applied five selectors across all three paradigms **strictly on `df_train`**, selecting the top `12` of `21` features on Shortcut-Ablated URL-Only (`42.9%` reduction) and top `20` of `50` features on Full Numeric (`60.0%` reduction):

- **Filter (`Filter_MI` & `Filter_mRMR`)**: Mutual Information (`mutual_info_classif`) and redundancy-aware mRMR penalizing pairwise correlation among selected features.
- **Wrapper (`Wrapper_RFE`)**: Recursive Feature Elimination using `L2 LogisticRegression` (`step=2`).
- **Embedded (`Embedded_L1` & `Embedded_RF`)**: True L1-regularized Logistic Regression (`l1_ratio=1.0` for `scikit-learn >= 1.8`) and Random Forest Gini impurity importance.
- **Consensus (`Consensus_TopK`)**: Features selected most consistently across all five methods.

| Track | Selector (`n_features`) | Val PR-AUC | Val F1 (Phish) | Val Recall @ FPR ≤ 1% | Val Brier |
| :--- | :--- | :---: | :---: | :---: | :---: |
| URL-Only (No SimIdx) | All Numeric (`21`) | `0.99905` | `0.99621` | `0.99587` | `0.00338` |
| URL-Only (No SimIdx) | `Filter_MI` (`12`) | `0.99906` | `0.99592` | `0.99587` | `0.00323` |
| URL-Only (No SimIdx) | `Filter_mRMR` (`12`) | `0.99882` | `0.99589` | `0.99530` | `0.00343` |
| URL-Only (No SimIdx) | `Wrapper_RFE` (`12`) | `0.99882` | `0.99554` | `0.99612` | `0.00334` |
| URL-Only (No SimIdx) | `Embedded_L1` (`12`) | `0.99884` | `0.99589` | `0.99631` | `0.00318` |
| URL-Only (No SimIdx) | **`Embedded_RF` (`12`)** | **`0.99919`** | `0.99618` | **`0.99651`** | **`0.00301`** |
| URL-Only (No SimIdx) | `Consensus_TopK` (`12`) | `0.99892` | `0.99605` | `0.99600` | `0.00316` |
| Full Numeric | All Numeric (`50`) vs. `Embedded_RF` (`20`) | `1.00000` / `1.00000` | `1.00000` / `1.00000` | `1.00000` / `1.00000` | `0.00009` / `0.00005` |

**Key Insight**: Using just **12 features selected by `Embedded_RF`** improves both Validation PR-AUC (`0.99905 → 0.99919`) and Recall @ FPR ≤ 1% (`0.99587 → 0.99651`) over all 21 features while lowering Brier error (`0.00338 → 0.00301`). On Full Numeric, cutting 50 features down to 20 preserves `1.00000` F1 and improves calibration (`0.00009 → 0.00005`).

![Week 3 Feature Selection Importance](figures/week3_feature_selection.png)

---

## 4. Advanced GBDTs, Stacking Ensemble & Out-of-Course Deep Tabular Model (`src/advanced_models.py`)

### 4.1 Gradient Boosted Trees & Domain-Grouped Stacking Ensemble
- **`LightGBM (Tuned)`**: Histogram-based leaf-wise gradient boosting (`300` trees, `num_leaves=63`, `lr=0.06`, `colsample=0.8`, `subsample=0.8`).
- **`XGBoost (Tuned)`**: Depth-wise gradient boosting (`300` trees, `max_depth=6`, `lr=0.06`, `tree_method="hist"` with CUDA acceleration), completing each full 5-fold CV + validation run in `4.25–7.02s`.
- **`Stacking Ensemble (LR + RF + LGBM + XGB)`**: Combines four structurally diverse model families (linear, bagged trees, leaf-wise GBDT, and depth-wise GPU GBDT) through an `L2 LogisticRegression` meta-learner trained strictly on 5-fold domain-grouped OOF probabilities (`0.25s` meta-fit).

### 4.2 Out-of-Course Deep Learning Model: Tabular ResNet (Gorishniy et al., 2021)
To satisfy the out-of-course deep learning requirement with strong scientific grounding, we implemented **TabularResNet** based on **Gorishniy et al. (2021)**, *"Revisiting Deep Learning Models for Tabular Data"* (NeurIPS 2021, arXiv:2106.11959).

- **Why TabularResNet?**: Gorishniy et al. demonstrated empirically across 11 heterogeneous tabular benchmarks that a properly regularized ResNet-style MLP—combining residual skip connections, Batch Normalization, SiLU activations, and Dropout—consistently outperforms vanilla MLPs and matches complex Transformer architectures (such as FT-Transformer) while remaining computationally practical and stable on medium-to-large tabular datasets.
- **Architecture & Leakage-Free Training**: Standardized numeric features and training-fold one-hot `TLD` embeddings pass through a `Linear(d_in, 128)` projection, two `TabularResBlock` modules (`BatchNorm1d → SiLU → Dropout(0.2) → Linear(128, 128)` repeated twice with an identity skip connection), and a `BatchNorm1d → SiLU → Linear(128, 1)` logit head. Training uses `BCEWithLogitsLoss`, `AdamW(lr=1.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, and **internal domain-grouped early stopping** (splitting only inside each training fold so `df_val` and `df_test` are never touched).

---

## 5. Comprehensive Model Comparison & Analysis

Table 1 summarizes **Validation (`35,963` URLs)** performance across all stages on our primary **Shortcut-Ablated URL-Only (`21` features)** stress test, followed by the full comparison across all three tracks in **Table 2**.

### Table 1: Validation Comparison on Shortcut-Ablated URL-Only (`21` features, No `URLSimilarityIndex`)

| Stage | Model | Val PR-AUC | Val F1 (Phish) | Val Rec @ FPR ≤ 1% | Val ROC-AUC | Val Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Week 2 Baseline | L2 Logistic Regression | `0.99866` | `0.99509` | `0.99473` | `0.99822` | `0.00383` |
| Week 3 AutoML v0.1 | Decision Tree (Tuned) | `0.99731` | `0.99281` | `0.99060` | `0.99748` | `0.00567` |
| Week 3 AutoML v0.1 | k-NN (Distance-Weighted) | `0.99745` | `0.99519` | `0.99434` | `0.99763` | `0.00371` |
| Week 3 AutoML v0.1 | Random Forest (Tuned) | `0.99907` | `0.99605` | `0.99593` | `0.99878` | `0.00338` |
| Week 3 AutoML v0.1 | Nystroem RBF-SVM (Calibrated) | `0.99896` | `0.99627` | **`0.99670`** | `0.99861` | `0.00296` |
| Week 3 Deep Learning | TabularResNet (Gorishniy et al.) | `0.99874` | `0.99630` | `0.99511` | `0.99832` | `0.00293` |
| Week 3 Advanced | LightGBM (Tuned) | `0.99902` | `0.99675` | `0.99638` | `0.99872` | **`0.00247`** |
| Week 3 Advanced | **XGBoost (Tuned)** | `0.99909` | **`0.99688`** | `0.99631` | `0.99879` | `0.00254` |
| Week 3 Ensemble | **Stacking (LR+RF+LGBM+XGB)** | **`0.99913`** | `0.99682` | `0.99663` | **`0.99885`** | `0.00258` |

### Table 2: Validation Summary on URL-Only (`22` num) & Full Tabular (`50` num + `TLD`)

| Model | URL-Only (22) PR-AUC | URL-Only (22) F1 | URL-Only (22) Brier | Full Tabular PR-AUC | Full Tabular F1 | Full Tabular Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| L2 Logistic Regression (Week 2) | `0.99991` | `0.99965` | `0.00030` | `1.00000` | `0.99984` | `0.00010` |
| Random Forest (AutoML v0.1) | **`0.99994`** | **`0.99984`** | `0.00019` | `1.00000` | `0.99997` | `0.00022` |
| LightGBM (Tuned) | `0.99993` | **`0.99984`** | **`0.00014`** | **`1.00000`** | **`1.00000`** | **`0.00000`** |
| XGBoost (Tuned) | `0.99990` | **`0.99984`** | **`0.00014`** | **`1.00000`** | **`1.00000`** | **`0.00000`** |
| Stacking Ensemble | **`0.99994`** | **`0.99984`** | **`0.00014`** | **`1.00000`** | **`1.00000`** | **`0.00000`** |
| TabularResNet (Deep Learning) | **`0.99994`** | `0.99978` | `0.00020` | `1.00000` | `0.99994` | `0.00005` |

### Analytical Takeaways
1. **Why GBDTs & Stacking Win on Harder Samples**: When `URLSimilarityIndex` is removed, **XGBoost** achieves the highest Validation F1 (`0.99688`), **Stacking** achieves the highest PR-AUC (`0.99913`) and ROC-AUC (`0.99885`), and **LightGBM** achieves the lowest probability calibration error (`0.00247`, a **`35.5%` reduction** from Logistic Regression's `0.00383`).
2. **Deep Learning vs. Gradient Boosting on Tabular Data**: Consistent with Gorishniy et al. (2021), `TabularResNet` clearly outperforms linear models, k-NN, and single Decision Trees (`F1 = 0.99630`, `Brier = 0.00293` vs. `0.00383` for Logistic Regression), while tree-based GBDTs (`XGBoost`/`LightGBM`) still edge ahead slightly on irregular tabular boundaries and train ~25× faster.
3. **Operational Gateway Trade-Off**: Even in **URL-Only pre-click mode** (no HTML fetching), the Stacking Ensemble reaches `PR-AUC = 0.99994` and `F1 = 0.99984`, nearly matching Full Tabular (`1.00000`) with zero webpage-fetch latency or exposure risk.

![Shortcut Ablation Model Comparison](figures/week3_shortcut_ablation_comparison.png)

![Zoomed PR and Calibration Curves](figures/week3_pr_calibration_comparison.png)

---

## 6. AI Governance Updates & Week 4 Handoff

- **AI Governance (`ai_governance/`)**: Added Week 3 entries for both Joseph RAYAR and Dhruvi Mistry in `PROMPT_LOG.md` (Entries 4–5) and `AI_AUDIT.md` (Flaws 4–5: catching $O(n^3)$ exact RBF-SVC / `LinearSVC(dual=True)` scaling bottlenecks and `scikit-learn 1.9`'s silent `penalty='l1'` fallback to L2 alongside redundant nested stacking fits).
- **Week 4 Plan**: Unlock the held-out Test set (`35,174` rows) for final evaluation with **95% bootstrap confidence intervals**, generate **SHAP explainability** plots for SOC threat indicators, perform error analysis, compile the final LaTeX report (`+2` bonus target), and package the compliant Moodle `.zip` archive.

---

## References
1. Prasad, A., & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning*. Computers & Security, 136, 103545.
2. Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep Learning Models for Tabular Data*. Advances in Neural Information Processing Systems (NeurIPS), 34, 18932–18943.
3. Ruta, D., et al. (2025). *ChatGPT for Univariate Statistics: Validation of AI-Assisted Data Analysis in Healthcare Research*. JMIR, PMC11845875.
