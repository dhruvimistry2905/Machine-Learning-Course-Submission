<img src="figures/esilv_logo.png" alt="ESILV Logo" width="72" />

# Week 2 Deliverable Report — Data Preparation and Baseline

**ESILV A4 (CCC2) · Machine Learning Project (2026–2027)**  
**Project Title**: Automated Phishing URL & Malicious Domain Detection Using Lexical, Structural, and Webpage Telemetry Features  
**Authors**: Joseph RAYAR (Modules M1 & M3) and Dhruvi Mistry (Modules M2 & M4)  
**Specialization**: Cybersecurity & Cloud Computing (CCC2)  
**GitHub Repository**: [github.com/Joseph-RAYAR/machine-learning-project](https://github.com/Joseph-RAYAR/machine-learning-project)

---

## Executive Summary

This report presents the Week 2 milestone deliverables—**Data Preparation, Exploratory Audit, and Baseline Modeling**—for our automated phishing detection project. Traditional enterprise defenses rely on reactive blocklists that often flag malicious domains only after credential harvesting has already taken place. Our goal is to build a leakage-free, reproducible Machine Learning pipeline capable of identifying phishing URLs proactively from lexical URL structure and webpage telemetry, while remaining interpretable for Security Operations Center (SOC) analysts.

During Week 2, we audited and cleaned the **PhiUSIIL Phishing URL Dataset** (`235,795` URLs), designed a strict **domain-grouped 70% / 15% / 15% split** so no website domain leaks across training and evaluation sets, analyzed feature correlations and dataset biases strictly on the training split, and benchmarked three progressive baselines. Notably, our audit uncovered a critical **structural shortcut bias** in the dataset: `100%` of legitimate examples share `URLSimilarityIndex = 100.0`, `IsHTTPS = 1`, and a `www.` prefix. Quantifying this early ensures that our Week 3 models are tested not only on raw benchmark scores, but also on genuine generalization when shortcut signals are ablated.

---

## 1. Week 2 Objectives & Deliverable Checklist

Every requirement defined for the Week 2 milestone has been implemented in modular Python scripts (`src/`), verified against the dataset, and documented in our governance logs (`ai_governance/`):

| Week 2 Objective | Status | Summary of Work Completed |
| :--- | :---: | :--- |
| Clean and preprocess the dataset | Completed | Verified schema (`0` missing values), remapped target labels, removed raw text identifiers, and isolated `TLD` for fold-safe encoding (`src/data_prep.py`, `src/baselines.py`). |
| Analyze features, missing values & target distribution | Completed | Audited class balance, collinearity (`|r| > 0.85`), and structural shortcut bias strictly on the training split (`src/eda_audit.py`). |
| Define training, validation & test sets | Completed | Constructed a deterministic (`random_state=42`) stratified 70/15/15 split grouped by registered `Domain` with zero domain overlap (`src/data_prep.py`). |
| Select and implement a baseline model | Completed | Implemented three progressive baselines: Dummy Majority-Class, Domain Heuristic Rule, and L2-Regularized Logistic Regression across three feature tracks (`src/baselines.py`). |
| Evaluate initial performance using appropriate metrics | Completed | Evaluated 5-fold domain-grouped CV and Validation performance using PR-AUC, F1-Score, Recall at `FPR ≤ 1%`, ROC-AUC, Brier Score, and calibration curves. |

---

## 2. Dataset Cleaning, Schema Audit & Leakage-Free Preprocessing

We use the **PhiUSIIL Phishing URL (Website) Dataset** (UCI Machine Learning Repository, Dataset ID `967`; Prasad & Chandra, 2024). The dataset contains **`235,795` website records** described by `56` columns and **`0` missing values**. Each record captures both **lexical URL attributes** (such as URL length, digit/special-character ratios, subdomain count, obfuscation flags, and HTTPS usage) and **webpage HTML/DOM telemetry** (such as line count, external/self redirects, hidden fields, password fields, and brand/social metadata).

To prepare the data cleanly without introducing data leakage:

1. **Target Remapping for Security Clarity**: In the original UCI file, `label = 1` denotes legitimate URLs (`57.19%`) and `label = 0` denotes phishing URLs (`42.81%`). Because security screening aims to detect malicious links, we remapped the target so that **`target = 1` represents Phishing** (`100,945` samples, `42.81%`) and **`target = 0` represents Legitimate** (`134,850` samples, `57.19%`). Precision, recall, F1, and PR-AUC therefore measure phishing detection directly.
2. **Removing Raw Identifiers**: Four text/identifier columns—`FILENAME`, `URL`, `Domain`, and `Title`—were excluded from model inputs so classifiers cannot memorize raw strings or file identifiers. `Domain` is retained exclusively as a grouping key when splitting the data.
3. **Schema Audit Fix for `TLD`**: Inspecting column data types revealed a fifth non-numeric column, `TLD` (Top-Level Domain, containing `695` distinct strings such as `com`, `org`, and `ru`). Passing `TLD` directly to a numeric scaler would fail at runtime, while encoding it before splitting would leak rare TLD statistics. We therefore separated the `50` numeric features from `TLD` and encapsulated `OneHotEncoder(handle_unknown="ignore", min_frequency=50)` alongside `StandardScaler()` inside a `scikit-learn` `ColumnTransformer` fitted exclusively on training folds.
4. **Operational Feature Scenarios**: To reflect real-world deployment trade-offs in cloud gateways, we evaluate models on three distinct feature sets:
   - **URL-Only (`22` numeric lexical features)**: Evaluates pre-click filtering where a gateway blocks malicious URLs immediately without fetching or parsing untrusted HTML.
   - **URL-Only Shortcut-Ablated (`21` numeric features)**: Removes `URLSimilarityIndex` to measure model resilience without the dataset's dominant similarity shortcut.
   - **Full Tabular (`50` numeric features + `TLD`)**: Evaluates full proxy inspection combining URL lexical features with webpage HTML/DOM telemetry.

---

## 3. Leakage-Free Train, Validation & Test Split

In PhiUSIIL, `220,086` unique domains appear across `235,795` URLs, meaning **`5,526` domains appear multiple times**. If a standard random split placed one URL from a domain in Training and another URL from the exact same domain in Validation or Test, models could memorize domain-specific patterns and produce overly optimistic metrics.

To prevent this, we split the dataset at the **unique-domain level** (`make_group_aware_split` in `src/data_prep.py`), stratified by each domain's majority label (`random_state = 42`), and verified with explicit set-disjoint assertions that **zero domains are shared** across splits:

| Split | Number of URLs | Dataset Share | Phishing Rate (`target = 1`) | Shared Domains Across Splits |
| :--- | :---: | :---: | :---: | :---: |
| **Train** (used with 5-fold group CV) | `164,658` | `69.83%` | `42.67%` | `0` |
| **Validation** (used for Week 2–3 comparison) | `35,963` | `15.25%` | `43.76%` | `0` |
| **Test** *(locked until Week 4 final evaluation)* | `35,174` | `14.92%` | `42.49%` | `0` |

As shown in **Figure 1**, the class proportions remain balanced across all three splits despite strict domain grouping, and the held-out Test set remains completely untouched during Week 2 and Week 3 model development.

![Group-Aware Split Class Distribution](figures/week2_class_balance.png)

---

## 4. Exploratory Data Analysis & Structural Shortcut-Bias Audit

All exploratory statistics and visualizations were computed **strictly on the Training split (`164,658` rows)** so that patterns in the Validation and Test sets could not influence preprocessing or modeling decisions.

### 4.1 Feature Correlations & Collinearity
**Figure 2** displays the 20 numeric features most strongly correlated with phishing (`target = 1`) in the training set:
- **Strongest negative correlations (more common on legitimate sites)**: `URLSimilarityIndex` ($r = -0.8616$), `HasSocialNet` ($r = -0.7836$), `HasCopyrightInfo` ($r = -0.7410$), `HasDescription` ($r = -0.6894$), `IsHTTPS` ($r = -0.6129$), and `DomainTitleMatchScore` ($r = -0.5835$).
- **Strongest positive correlations (more common on phishing sites)**: `SpacialCharRatioInURL` ($r = +0.5383$), `DegitRatioInURL`, and `NoOfOtherSpecialCharsInURL`.
- **Highly collinear pairs (`|r| > 0.85`)**: `URLLength` correlates strongly with `NoOfLettersInURL` ($r = 0.9731$), and `DomainTitleMatchScore` correlates strongly with `URLTitleMatchScore` ($r = 0.9659$). In linear models, collinearity can destabilize individual feature weights, which motivates regularization now and feature selection in Week 3.

![Top 20 Feature Correlations](figures/week2_correlation_top20.png)

### 4.2 Critical Discovery: Structural Shortcut Bias
Auditing feature distributions by class revealed a major dataset artifact (**Figure 3**):
- **`URLSimilarityIndex`**: **100.00% of Legitimate URLs** in the training set have an exact value of `100.0` (zero variance), whereas Phishing URLs span a wide range with a mean of `49.88`.
- **`IsHTTPS` and `www.` prefix**: **100.00% of Legitimate URLs** in the training set use HTTPS (`IsHTTPS = 1`) and begin with `www.`, compared to `48.80%` (`IsHTTPS = 1`) and `41.67%` (`www.`) among Phishing URLs.

In real-world enterprise traffic, modern phishing campaigns routinely deploy valid HTTPS certificates and legitimate websites do not always use `www.`. A classifier that relies blindly on these shortcuts will achieve deceptively high benchmark scores on PhiUSIIL while remaining vulnerable to HTTPS-enabled phishing in production.

![Structural Shortcut Bias Audit](figures/week2_shortcut_bias_audit.png)

---

## 5. Baseline Implementation & Initial Experimental Results

Following our evaluation strategy, we implemented three progressive baselines inside leakage-free `scikit-learn` pipelines (`src/baselines.py`). Rather than relying on accuracy alone—which is insensitive to false alarms and class imbalance—we evaluate models using **PR-AUC** (Precision-Recall Area Under the Curve), **F1-Score (Phishing)**, **Recall at a strict False Positive Rate cap of `FPR ≤ 1%`** (critical in enterprise SOCs so legitimate business sites are not blocked), **ROC-AUC**, and **Brier Score** (which measures probability calibration quality, where lower is better).

| Model | Feature Set | Split | PR-AUC | F1 (Phishing) | Recall @ FPR ≤ 1% | ROC-AUC | Brier Score | Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Majority-Class | N/A | Train 5-Fold CV | `0.42673` | `0.00000` | `0.00000` | `0.50000` | `0.42673` | `0.57327` |
| Dummy Majority-Class | N/A | Validation | `0.43759` | `0.00000` | `0.00000` | `0.50000` | `0.43759` | `0.56241` |
| Domain Heuristic (`HTTPS/IP`) | URL Rule | Train (Direct) | `0.72291` | `0.68131` | `0.51665` | `0.75833` | `0.20626` | `0.79374` |
| Domain Heuristic (`HTTPS/IP`) | URL Rule | Validation | `0.70780` | `0.64907` | `0.48046` | `0.74023` | `0.22734` | `0.77266` |
| L2 Logistic Regression | URL-Only (`22` num) | Train 5-Fold CV | `0.99995` | `0.99965` | `0.99986` | `0.99993` | `0.00025` | `0.99970` |
| L2 Logistic Regression | URL-Only (`22` num) | Validation | `0.99991` | `0.99965` | `0.99975` | `0.99987` | `0.00030` | `0.99969` |
| L2 Logistic Regression | URL-Only (No `URLSimilarityIndex`, `21` num) | Train 5-Fold CV | `0.99869` | `0.99545` | `0.99442` | `0.99839` | `0.00355` | `0.99613` |
| L2 Logistic Regression | URL-Only (No `URLSimilarityIndex`, `21` num) | Validation | `0.99866` | `0.99509` | `0.99473` | `0.99822` | `0.00383` | `0.99572` |
| L2 Logistic Regression | Full Tabular (`50` num + `TLD`) | Train 5-Fold CV | `1.00000` | `0.99988` | `0.99999` | `1.00000` | `0.00009` | `0.99990` |
| L2 Logistic Regression | Full Tabular (`50` num + `TLD`) | Validation | `1.00000` | `0.99984` | `1.00000` | `1.00000` | `0.00010` | `0.99986` |

### Interpreting What These Results Tell Us
1. **Why Accuracy Fails (Dummy Baseline)**: Always predicting "Legitimate" achieves `56.24%` Validation accuracy while catching **`0.00%` of phishing attacks** (`F1 = 0.00000`). This confirms why accuracy is unsuitable for security screening.
2. **Limits of Simple Security Rules (Domain Heuristic)**: Flagging URLs that lack HTTPS or use raw IP addresses improves over random guessing (`0.70780` Validation PR-AUC), yet still misses more than half of phishing URLs (`0.48046` Recall at `FPR ≤ 1%`) because nearly half of phishing sites in the dataset already use HTTPS.
3. **Primary Algorithmic Baseline (L2 Logistic Regression)**: Combining standardized lexical features pushes Validation PR-AUC to `0.99991` (URL-Only) and `1.00000` (Full Tabular), with close alignment between 5-fold CV and Validation scores—confirming there is no overfitting or train/validation leakage.
4. **Impact of Shortcut Ablation (**Figures 4 & 5**)**: Removing `URLSimilarityIndex` from the URL-Only baseline causes Validation F1 to drop from `0.99965` to `0.99509`, Recall@FPR≤1% to drop from `0.99975` to `0.99473`, and **Brier calibration error to increase over 12× (`0.00030 → 0.00383`)**, visible as larger deviations from the diagonal in **Figure 5**. This proves that `URLSimilarityIndex` was masking harder boundary cases.

![Validation PR and ROC Curves](figures/week2_baseline_pr_roc.png)

![Validation Calibration Curve](figures/week2_baseline_calibration.png)

---

## 6. Risks, Failure Modes & Prioritized Plan for Week 3

- **Identified Methodological Risks**:
  1. *Shortcut Over-Reliance*: Models trained on unfiltered features can achieve near-perfect PhiUSIIL metrics by exploiting `URLSimilarityIndex = 100.0` and `IsHTTPS = 1` rather than generalizable threat indicators.
  2. *Operational Latency vs. Visibility*: Full tabular features achieve slightly higher scores than URL-only features (`1.00000` vs. `0.99991` PR-AUC), but require fetching and parsing untrusted HTML pages in production.
  3. *Feature Collinearity*: High correlation among URL character counts and title-match features can obscure feature importance unless addressed by feature selection.
- **Prioritized Plan for Week 3**:
  1. Implement **AutoML v0.1** (`DecisionTree`, `k-NN`, and `RandomForest`) under the same domain-grouped CV protocol (`requirements.txt` pinned).
  2. Apply **Filter, Wrapper, and Embedded feature selection** (Mutual Information, mRMR, RFE, and Lasso L1) on both full and shortcut-ablated feature sets.
  3. Train **Gradient Boosted Decision Trees (LightGBM / XGBoost)** and an **out-of-course deep tabular model** (TabNet or FT-Transformer), comparing against our Week 2 baselines and Prasad & Chandra (2024).
  4. Continue logging all high-stakes modeling prompts and verified error audits in `ai_governance/PROMPT_LOG.md` and `ai_governance/AI_AUDIT.md`.
