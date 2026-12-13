# Automated Phishing URL & Malicious Domain Detection

**ESILV A4 — Cybersecurity & Cloud Computing (CCC2) | Machine Learning Project (2026–2027)**  
**Authors:** Joseph RAYAR (Modules M1 & M3) · Dhruvi Mistry (Modules M2 & M4)

An end-to-end, leakage-free machine learning pipeline and live pre-click URL scanner built on the **PhiUSIIL Phishing URL Dataset** (UCI ML Repository ID `967`, `235,795` URLs, `54` features). The project compares fast **URL-only lexical filtering** against **full webpage inspection**, controls false alarms at `FPR <= 1%`, quantifies uncertainty with `1,000`-resample bootstrap confidence intervals, and explains predictions using `TreeSHAP`.

---

## 1. Key Findings & Experimental Rigor

1. **Leakage-Free Domain-Grouped Split (`70% / 15% / 15%`):**  
   PhiUSIIL contains `220,086` unique domains, including `5,526` domains with multiple URLs. Standard random splitting leaks identical websites across splits. We grouped strictly by registered `Domain` (`random_state=42`, verified `0` overlapping domains across splits):
   - **Train:** `164,658` URLs (`42.67%` phishing)
   - **Validation:** `35,963` URLs (`43.76%` phishing)
   - **Held-Out Test:** `35,174` URLs (`42.49%` phishing)
   - **Missing Values:** `0` across all `54` raw features (`50` numeric + categorical `TLD`; identifiers `FILENAME`, `URL`, `Domain`, and `Title` excluded from modeling).

2. **Structural Shortcut-Bias Discovery:**  
   Training-set auditing (`src/eda_audit.py`) showed that `100.0%` of legitimate URLs in PhiUSIIL share `URLSimilarityIndex = 100.0`, `IsHTTPS = 1`, and a `www.` prefix (compared to `48.80%` `IsHTTPS = 1` and `41.67%` `www.` among phishing URLs). To prevent models from relying solely on this dataset artifact, we benchmarked three tracks:
   - **Shortcut-Ablated URL-Only (`21` numeric features):** URL lexical signals without `URLSimilarityIndex` (primary honest benchmark).
   - **Standard URL-Only (`22` numeric features):** All URL lexical features including `URLSimilarityIndex`.
   - **Full Tabular (`50` numeric features + `TLD`):** URL features combined with HTML/DOM webpage telemetry.

3. **Feature Selection (Train-Only):**  
   Using `Embedded_RF` on `df_train` (`src/feature_selection.py`):
   - **Shortcut-Ablated URL-Only:** Reduced `21 -> 12` features (`42.9%` smaller) while maintaining Validation `PR-AUC = 0.99919`, `F1 = 0.99618`, and `Recall @ 1% FPR = 0.99651`.
   - **Full Numeric:** Reduced `50 -> 20` features (`60.0%` smaller) while preserving Validation `F1 = 1.00000`.

---

## 2. Models & Held-Out Test Results (`35,174` Unseen URLs)

Across Weeks 2–4, we progressed from baselines (`DummyClassifier`, domain heuristic `(IsHTTPS == 0) | (IsDomainIP == 1)`, and `L2 Logistic Regression`) through AutoML v0.1 (`Decision Tree`, `k-NN`, calibrated `Nystroem + LinearSVC`, `Random Forest`) to `LightGBM`, `XGBoost`, a domain-grouped out-of-fold `Stacking Ensemble (LR + RF + LGBM + XGB)`, and **TabularResNet** (Gorishniy et al., NeurIPS 2021).

### Shortcut-Ablated URL-Only Track (`21` Features, `95%` Bootstrap CIs)

| Model | PR-AUC | F1 (Phishing) | Recall @ 1% FPR | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy Majority-Class | `0.42486` | `0.00000` | `0.00000` | `0.50000` | `0.42486` |
| L2 Logistic Regression (Baseline) | `0.99904` | `0.99560` | `0.99525` | `0.99883` | `0.00328` |
| Random Forest (Tuned) | `0.99940` | `0.99702` | `0.99692` | `0.99925` | `0.00266` |
| TabularResNet (Deep Learning) | `0.99917` | `0.99722` | `0.99605` | `0.99896` | `0.00223` |
| XGBoost (Tuned) | `0.99942` | `0.99762` | `0.99672` | `0.99932` | `0.00186` |
| LightGBM (Tuned) | `0.99922` | `0.99785` | `0.99712` | `0.99905` | `0.00172` |
| **Stacking Ensemble (`LR+RF+LGBM+XGB`)** | **`0.99943`** | **`0.99785`** | **`0.99699`** | **`0.99932`** | **`0.00175`** |

### Standard Tracks Summary (Held-Out Test Set)
- **URL-Only (`22` features):** `LightGBM`, `XGBoost`, `Stacking Ensemble`, and `TabularResNet` all reach `F1 = 0.99983` and `Brier = 0.00014` (`PR-AUC = 0.99990–0.99991`).
- **Full Tabular (`50` features + `TLD`):** `LightGBM` and `Stacking Ensemble` reach `PR-AUC = 1.00000`, `F1 = 1.00000`, `Recall @ 1% FPR = 1.00000`, and `Brier = 0.00000`.

---

## 3. Error Analysis & TreeSHAP Explainability

- **False Negative Reduction (`54.3%`):** On the Shortcut-Ablated URL-Only Test set, `Stacking Ensemble` cuts missed phishing URLs from `129` (`L2 Logistic Regression`, `2` FP) down to `59` (`5` FP, `FPR = 0.025%`).
- **Hardest Phishing Cases:** `100.0%` of the remaining `59` False Negatives use HTTPS (`IsHTTPS = 1`) and are short (`28.34` mean URL characters vs. `45.83` for True Positives).
- **Top TreeSHAP Drivers:**
  - *Shortcut-Ablated URL-Only:* `IsHTTPS` (`4.626`), `LetterRatioInURL` (`2.245`), `NoOfOtherSpecialCharsInURL` (`1.697`), `DomainLength` (`1.614`), `URLLength` (`0.858`).
  - *Full Tabular:* `URLSimilarityIndex` (`10.803`), `LineOfCode` (`2.275`), `IsHTTPS` (`1.309`), `NoOfExternalRef` (`1.208`).

---

## 4. Live Pre-Click Web Application ([`PhishGuard AI`](https://github.com/Joseph-RAYAR/machine-learning-project/tree/main/web_app))

The standalone FastAPI application in [`web_app/`](https://github.com/Joseph-RAYAR/machine-learning-project/tree/main/web_app) scores any pasted URL in real time using `LightGBM` trained on `21` lexical URL features without fetching untrusted webpage HTML, and displays per-URL `TreeSHAP` explanations.

```powershell
# Run from the repository root
.\.venv\Scripts\uvicorn.exe web_app.app:app --host 127.0.0.1 --port 8050
```
Then open `http://127.0.0.1:8050` in your browser. See `web_app/README.md` for details.

---

## 5. Repository Structure

```text
├── requirements.txt                           # Pinned Python dependencies
├── src/
│   ├── data_prep.py                           # PhiUSIIL loader, label remap, domain-grouped split
│   ├── eda_audit.py                           # Train-only EDA, collinearity, shortcut-bias audit
│   ├── metrics_utils.py                       # PR-AUC, F1, Recall@1%FPR, Brier, bootstrap CIs
│   ├── baselines.py                           # Dummy, Heuristic Rule, and L2 Logistic Regression
│   ├── automl_v01.py                          # Decision Tree, k-NN, Nystroem SVM, Random Forest CV
│   ├── feature_selection.py                   # Filter (MI/mRMR), Wrapper (RFE), Embedded (L1/RF)
│   ├── advanced_models.py                     # LightGBM, XGBoost, OOF Stacking, TabularResNet
│   └── week4_final_eval.py                    # Test evaluation, 95% CIs, error audit, TreeSHAP
├── web_app/                                   # Standalone FastAPI + LightGBM live URL scanner
├── report/
│   ├── Report_Group_RAYAR_Mistry.pdf          # Final scientific report (LaTeX-compiled PDF)
│   ├── Presentation_Group_RAYAR_Mistry.pptx   # Final defense slides (.pptx and .pdf)
│   ├── Week_2_Data_Prep_and_Baseline_Report.pdf
│   ├── Week_3_Model_Development_and_Experiments_Report.pdf
│   ├── figures/                               # High-resolution evaluation & SHAP charts
│   └── *.csv / *.json / *.md                  # Saved benchmark tables and quantitative logs
├── ai_governance/
│   ├── CONTRIBUTIONS.md                       # Team M1–M4 ownership matrix
│   ├── PROMPT_LOG.md                          # Documented prompt engineering guardrails
│   └── AI_AUDIT.md                            # Caught flaws, root causes, and verified fixes
└── data/                                      # Local dataset cache (gitignored)
```

---

## 6. Reproducing the Pipeline

1. **Create environment & install dependencies (Python 3.12):**
   ```powershell
   uv venv .venv --python 3.12
   uv pip install -r requirements.txt
   ```
2. **Run stages in order from the repository root:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.data_prep
   .\.venv\Scripts\python.exe -m src.eda_audit
   .\.venv\Scripts\python.exe -m src.baselines
   .\.venv\Scripts\python.exe -m src.automl_v01
   .\.venv\Scripts\python.exe -m src.feature_selection
   .\.venv\Scripts\python.exe -m src.advanced_models
   .\.venv\Scripts\python.exe -m src.week4_final_eval
   ```

---

## 7. Team & Module Ownership

| Member | Modules | Responsibilities |
| :--- | :--- | :--- |
| **Joseph RAYAR** | **M1 & M3** | Schema audit, Domain-grouped split, progressive baselines, AutoML v0.1, test bootstrap CIs, error analysis, packaging |
| **Dhruvi Mistry** | **M2 & M4** | Train-only EDA, shortcut-bias audit, feature selection, `LightGBM`/`XGBoost`/`Stacking`/`TabularResNet`, TreeSHAP, final report & slides |
