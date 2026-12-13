<img src="figures/esilv_logo.png" alt="ESILV Logo" width="72" />

# Final Scientific Report — Automated Phishing URL & Malicious Domain Detection

**ESILV A4 (CCC2) · Machine Learning Project (2026–2027)**  
**Authors**: Joseph RAYAR (Modules M1 & M3) and Dhruvi Mistry (Modules M2 & M4)  
**Specialization**: Cybersecurity & Cloud Computing (CCC2)  
**LaTeX Source**: [Report_Group_RAYAR_Mistry.tex](Report_Group_RAYAR_Mistry.tex)  
**Repository**: [github.com/Joseph-RAYAR/machine-learning-project](https://github.com/Joseph-RAYAR/machine-learning-project)

---

## Executive Summary & Abstract

Traditional enterprise blocklists reactively block phishing URLs only after credential theft has already occurred. This study builds a complete, reproducible, leakage-free Machine Learning pipeline on the **PhiUSIIL Phishing URL Dataset** (UCI ID `967`, `235,795` URLs, `54` features) comparing fast **pre-click URL-only screening** against **full HTML/DOM proxy inspection**. Using a strict domain-grouped `70% / 15% / 15%` split (`0` shared domains across splits), training-only exploratory audits uncovered a severe **structural shortcut bias**: `100.00%` of legitimate URLs share `URLSimilarityIndex = 100.0`, `IsHTTPS = 1`, and a `www.` prefix.

Across four progressive stages—(1) Week 2 Baselines, (2) Week 3 AutoML v0.1, (3) Filter/Wrapper/Embedded Feature Selection, and (4) LightGBM, XGBoost, OOF Stacking Ensemble, and an out-of-course **TabularResNet** (Gorishniy et al., NeurIPS 2021)—we benchmarked every model family across all three tracks. On the held-out Test set (`35,174` URLs) under the rigorous Shortcut-Ablated URL-Only track, our **Stacking Ensemble** achieves **PR-AUC = `0.99943`** (`95%` CI `[0.99920, 0.99963]`), **F1 = `0.99785`** (`[0.99736, 0.99835]`), **Recall @ FPR ≤ 1% = `0.99699`**, and cuts False Negatives by **54.3%** vs. Logistic Regression (`129 → 59`), while **TreeSHAP** explains key threat indicators for Security Operations Center (SOC) analysts.

---

## 1. Business Scope & Cybersecurity Motivation

Security Operations Centers (SOCs) and Secure Web Gateways (SWGs) require real-time classifiers capable of blocking zero-day phishing links proactively before credential submission:
1. **Ultra-Low False-Alarm Tolerance (`Recall @ FPR <= 1%`)**: Blocking legitimate business websites disrupts operations.
2. **Calibrated Risk Probabilities (`Brier Score`)**: Thresholds for quarantine vs. analyst triage require reliable probability estimates.
3. **Pre-Click Safety vs. Inspection Depth**: Comparing zero-HTML-fetch **URL-Only** classification against **Full Tabular** URL + DOM telemetry.
4. **Explainable Alerts**: Providing auditable `TreeSHAP` explanations for SOC triage.

---

## 2. Problem Formalisation & Methods

Given feature vector $x_i \in \mathbb{R}^d$, we predict $P(Y_i = 1 \mid x_i) \in [0, 1]$, where **`target = 1` represents Phishing (`42.81%`)** and **`target = 0` represents Legitimate (`57.19%`)**, evaluated across three tracks:
- **Track A — Shortcut-Ablated URL-Only (`21` numeric features)**: URL lexical cues excluding `URLSimilarityIndex`.
- **Track B — Standard URL-Only (`22` numeric features)**: All URL lexical cues including `URLSimilarityIndex`.
- **Track C — Full Tabular (`50` numeric + categorical `TLD`)**: Complete URL and HTML/DOM features.

### Model Progression & Algorithms
1. **Baselines (Week 2)**: Dummy Majority-Class, Domain Heuristic (`(IsHTTPS == 0) | (IsDomainIP == 1)`), L2 Logistic Regression (`C=1.0`).
2. **AutoML v0.1 (Week 3)**: Decision Tree (`depth=8, leaf=20` ablated; `depth=20, leaf=5` standard/full), Distance-Weighted k-NN (`k=15, algorithm="brute"`, numeric tracks), Calibrated RBF-SVM (`Nystroem(n_components=150) + LinearSVC(dual=False) + CalibratedClassifierCV(cv=3)`), Random Forest (`150` trees, `depth=16, leaf=3` ablated/full; `depth=None, leaf=2` URL-22).
3. **Feature Selection (Week 3)**: Filter (`MI`, `mRMR`), Wrapper (`RFE`), Embedded (`Lasso l1_ratio=1.0`, `RandomForest`), Consensus Top-K (`21 -> 12` & `50 -> 20`).
4. **Advanced GBDTs, Stacking & Deep Learning (Weeks 3–4)**: LightGBM (`n_estimators=300, lr=0.06, num_leaves=63`), XGBoost (`n_estimators=300, lr=0.06, max_depth=6, tree_method='hist'`), OOF `Stacking Ensemble`, and out-of-course **TabularResNet** (`width=128`, `n_blocks=2`, `BatchNorm1d -> SiLU -> Dropout(0.2) -> Linear` with skip connections, `AdamW`, cosine annealing, domain-grouped early stopping).

---

## 3. Methodology: Data Audit, Leakage Control & Feature Selection

- **Dataset Integrity**: `235,795` rows, `0` missing values, `54` feature columns (`50` numeric + `TLD` with `695` strings); raw identifiers (`FILENAME`, `URL`, `Domain`, `Title`) excluded.
- **Collinearity & Shortcut Audit (`df_train`)**: High collinearity between `URLLength` & `NoOfLettersInURL` ($r=0.9731$) and `DomainTitleMatchScore` & `URLTitleMatchScore` ($r=0.9659$). `100.00%` of legitimate URLs share `URLSimilarityIndex = 100.0`, `IsHTTPS = 1`, and `www.` prefix (vs. `41.67%` `www.` and `48.80%` `IsHTTPS` for phishing).
- **Domain-Grouped Split (`random_state=42`)**: Zero shared domains across `Train` (`164,658`), `Validation` (`35,963`), and `Test` (`35,174`).
- **Feature Selection (`Embedded_RF`, Val)**: Reduced `21 -> 12` ablated URL features (`42.9%` reduction, `PR-AUC = 0.99919`, `F1 = 0.99618`, `Rec@1%FPR = 0.99651`) and `50 -> 20` full numeric (`60.0%` reduction, `F1 = 1.00000`).

---

## 4. Results: Overfitting Check & Held-Out Test Comparison

- **Train 5-Fold CV vs. Validation (Overfitting Audit)**: Across Weeks 2 and 3 on Shortcut-Ablated URL-Only, all tuned models remain tightly aligned (`CV PR-AUC = 0.99902` vs `Val PR-AUC = 0.99913` for Stacking Ensemble; Logistic Regression `0.99869` vs `0.99866`; LightGBM `0.99900` vs `0.99902`; XGBoost `0.99907` vs `0.99909`; TabularResNet `0.99884` vs `0.99874`).
- **Held-Out Test (`35,174` URLs, `1,000`-Resample `95%` Bootstrap CIs — Shortcut-Ablated URL-Only)**:
  - Dummy Majority-Class: `PR-AUC 0.42486`, `F1 0.00000`, `Rec@1%FPR 0.00000`, `Brier 0.42486`
  - L2 Logistic Regression: `PR-AUC 0.99904`, `F1 0.99560`, `Rec@1%FPR 0.99525`, `Brier 0.00328`
  - Random Forest (Tuned): `PR-AUC 0.99940`, `F1 0.99702`, `Rec@1%FPR 0.99692`, `Brier 0.00266`
  - TabularResNet (Deep Learning): `PR-AUC 0.99917`, `F1 0.99722`, `Rec@1%FPR 0.99605`, `Brier 0.00223`
  - XGBoost (Tuned): `PR-AUC 0.99942`, `F1 0.99762`, `Rec@1%FPR 0.99672`, `Brier 0.00186`
  - LightGBM (Tuned): `PR-AUC 0.99922`, `F1 0.99785`, `Rec@1%FPR 0.99712`, `Brier 0.00172`
  - Stacking Ensemble (`LR+RF+LGBM+XGB`): `PR-AUC 0.99943`, `F1 0.99785`, `Rec@1%FPR 0.99699`, `Brier 0.00175`
- **Standard Tracks (Held-Out Test)**: On Standard URL-Only (`22` features), `LightGBM`, `XGBoost`, `Stacking`, and `TabularResNet` achieve `F1 = 0.99983` and `Brier = 0.00014`. On Full Tabular (`50+TLD`), `LightGBM` and `Stacking` reach `PR-AUC = 1.00000`, `F1 = 1.00000`, and `Brier = 0.00000`.

---

## 5. Error Analysis, SHAP & Operational Conclusions

- **Error Analysis**: Stacking Ensemble cuts False Negatives by `54.3%` vs. Logistic Regression (`129 → 59`) with `5` False Positives (`FPR = 0.025%`). Across Logistic Regression, XGBoost, and Stacking, `100.0%` of remaining False Negatives use HTTPS (`IsHTTPS = 1`) and exhibit short lengths (`28.34` mean chars vs `45.83` for True Positives).
- **TreeSHAP**: In Full Tabular mode, `URLSimilarityIndex` (`10.803`) dominates `LineOfCode` (`2.275`). Under shortcut ablation, models rely on genuine lexical cues (`IsHTTPS 4.626`, `LetterRatioInURL 2.245`, `NoOfOtherSpecialCharsInURL 1.697`, `DomainLength 1.614`, `TLDLegitimateProb 0.509`).
- **Live Scanner & Governance**: Standalone FastAPI + LightGBM URL scanner (`web_app/`), fixed `random_state = 42`, pinned `requirements.txt`, and documented `ai_governance/` logs.
