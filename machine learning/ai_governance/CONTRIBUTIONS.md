# Team Contributions & Module Ownership

**Project**: Automated Phishing URL & Malicious Domain Detection Using Lexical, Structural, and Webpage Telemetry Features  
**Specialization**: ESILV A4 — Cybersecurity & Cloud Computing (CCC2)  
**Team Members**: Joseph RAYAR, Dhruvi Mistry

## Module Ownership Matrix

| Module | Owner | Scope & Responsibilities | Implemented Files |
| :--- | :--- | :--- | :--- |
| **M1** | Joseph RAYAR | Data audit, schema verification, EDA, leakage-free group-aware (`Domain`) Train/Val/Test split design, error analysis | `src/data_prep.py`, `src/week4_final_eval.py` (error analysis & CIs) |
| **M2** | Dhruvi Mistry | Preprocessing pipeline, URL-only vs. full-feature audit, structural shortcut-bias analysis, Filter/Wrapper/Embedded Feature Selection | `src/eda_audit.py`, `src/feature_selection.py`, `src/metrics_utils.py` |
| **M3** | Joseph RAYAR | Progressive baselines (Dummy, Heuristic Rule, L2 Logistic Regression), AutoML Pipeline (v0.1), calibration, deterministic reproducibility (`requirements.txt`, seeds), Moodle archive assembly | `src/baselines.py`, `src/automl_v01.py`, `src/week4_final_eval.py` (bootstrap CIs), `requirements.txt` |
| **M4** | Dhruvi Mistry | Advanced models (LightGBM, GPU-accelerated XGBoost), Stacking Ensemble, out-of-course deep tabular model (`TabularResNet`), SHAP interpretability, final scientific report & slides | `src/advanced_models.py`, `src/week4_final_eval.py` (SHAP), `report/` |

## Shared AI Governance Commitment
- Both members co-authored `ai_governance/PROMPT_LOG.md` (6 high-stakes prompt interactions: 3 led by Joseph RAYAR, 3 led/co-authored by Dhruvi Mistry).
- Both members co-authored `ai_governance/AI_AUDIT.md` (5+ substantive error catches and verified fixes across both students).
