# Week 2 EDA & Structural Shortcut-Bias Summary (Train Split Only)

## 1. Dataset & Group-Aware Split Integrity
- **Total instances**: 235,795 | **Missing values**: 0
- **Features**: 50 numeric + 1 categorical (`TLD`) full features (22 URL-only lexical features)
- **Unique Domains**: 220,086 (5,526 domains appear multiple times)
- **Train / Val / Test rows**: 164,658 / 35,963 / 35,174
- **Phishing prevalence (Train / Val / Test)**: 0.4267 / 0.4376 / 0.4249

## 2. Structural Shortcut-Bias Audit (Train Split)
- `www.` prefix rate — Legitimate: **100.00%** vs. Phishing: **41.67%**
- `IsHTTPS == 1` rate — Legitimate: **100.00%** vs. Phishing: **48.80%**
- Mean `URLSimilarityIndex` — Legitimate: **100.00** vs. Phishing: **49.88**

## 3. High Collinearity Pairs (`|r| > 0.85`, Top 10)
- `URLLength` vs. `NoOfLettersInURL`: r = 0.9731
- `DomainTitleMatchScore` vs. `URLTitleMatchScore`: r = 0.9659
