"""M3: Progressive Baselines & Leakage-Free Evaluation Pipeline.

Owner: Joseph RAYAR (Module M3)
Implements:
  1. Dummy Majority-Class Classifier
  2. Simple Domain Heuristic Rule (IsHTTPS == 0 or IsDomainIP == 1)
  3. Primary Algorithmic Baseline: L2-Regularized Logistic Regression inside
     a scikit-learn Pipeline (StandardScaler + OneHotEncoder fitted strictly inside training folds)
Evaluated across both Full-Feature (URL + DOM + TLD) and URL-Only operational sets.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import (
    PROJECT_ROOT,
    RANDOM_STATE,
    get_feature_sets,
    load_and_audit_raw_data,
    make_group_aware_split,
    make_group_cv_folds,
)

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
METRICS_CSV_PATH = PROJECT_ROOT / "report" / "week2_baseline_metrics.csv"
SUMMARY_MD_PATH = PROJECT_ROOT / "report" / "week2_baseline_summary.md"


def recall_at_max_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    """Compute highest True Positive Rate achievable with False Positive Rate <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute primary and secondary security classification metrics."""
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "f1_phishing": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 5),
        "recall_at_fpr_1pct": round(recall_at_max_fpr(y_true, y_prob, max_fpr=0.01), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
    }


def heuristic_predict(df_slice: pd.DataFrame) -> np.ndarray:
    """Domain heuristic: flag IsHTTPS == 0 or IsDomainIP == 1 as Phishing (1)."""
    return ((df_slice["IsHTTPS"] == 0) | (df_slice["IsDomainIP"] == 1)).astype(int).to_numpy()


def build_logreg_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    """Build leakage-free ColumnTransformer + L2 LogisticRegression pipeline."""
    transformers = [("num", StandardScaler(), numeric_cols)]
    if categorical_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), categorical_cols)
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
    ])


def run_baselines() -> pd.DataFrame:
    """Run 5-fold group-aware CV on Train and evaluate on held-out Validation set."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_audit_raw_data()
    full_num_cols, cat_cols, url_cols = get_feature_sets(df)
    train_idx, val_idx, _ = make_group_aware_split(df)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)

    y_train = df_train["target"].to_numpy()
    y_val = df_val["target"].to_numpy()
    cv_folds = make_group_cv_folds(df_train, n_splits=5)

    rows = []
    val_curves = {}

    # 1. Dummy Majority-Class Baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy_oof_prob = cross_val_predict(
        dummy, df_train[url_cols], y_train, cv=cv_folds, method="predict_proba"
    )[:, 1]
    dummy_oof_pred = (dummy_oof_prob >= 0.5).astype(int)
    rows.append({
        "model": "Dummy Majority-Class",
        "feature_set": "N/A",
        "split": "Train 5-Fold CV",
        **compute_metrics(y_train, dummy_oof_prob, dummy_oof_pred),
    })

    dummy.fit(df_train[url_cols], y_train)
    dummy_val_prob = dummy.predict_proba(df_val[url_cols])[:, 1]
    dummy_val_pred = dummy.predict(df_val[url_cols])
    rows.append({
        "model": "Dummy Majority-Class",
        "feature_set": "N/A",
        "split": "Validation",
        **compute_metrics(y_val, dummy_val_prob, dummy_val_pred),
    })

    # 2. Domain Heuristic Baseline
    heur_train_pred = heuristic_predict(df_train)
    rows.append({
        "model": "Domain Heuristic (HTTPS/IP)",
        "feature_set": "URL Rule",
        "split": "Train (Direct)",
        **compute_metrics(y_train, heur_train_pred.astype(float), heur_train_pred),
    })

    heur_val_pred = heuristic_predict(df_val)
    rows.append({
        "model": "Domain Heuristic (HTTPS/IP)",
        "feature_set": "URL Rule",
        "split": "Validation",
        **compute_metrics(y_val, heur_val_pred.astype(float), heur_val_pred),
    })

    # 3. L2-Regularized Logistic Regression Baseline (URL-only vs Full-feature + Shortcut Ablation)
    url_no_sim_cols = [c for c in url_cols if c != "URLSimilarityIndex"]
    configs = [
        ("URL-Only (22 numeric)", url_cols, []),
        ("URL-Only (No URLSimilarityIndex, 21 num)", url_no_sim_cols, []),
        (f"Full Tabular ({len(full_num_cols)} num + TLD)", full_num_cols, cat_cols),
    ]
    for label, num_c, cat_c in configs:
        use_cols = num_c + cat_c
        pipe = build_logreg_pipeline(num_c, cat_c)

        oof_prob = cross_val_predict(
            pipe, df_train[use_cols], y_train, cv=cv_folds, method="predict_proba", n_jobs=1
        )[:, 1]
        oof_pred = (oof_prob >= 0.5).astype(int)
        rows.append({
            "model": "L2 Logistic Regression",
            "feature_set": label,
            "split": "Train 5-Fold CV",
            **compute_metrics(y_train, oof_prob, oof_pred),
        })

        pipe.fit(df_train[use_cols], y_train)
        val_prob = pipe.predict_proba(df_val[use_cols])[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        rows.append({
            "model": "L2 Logistic Regression",
            "feature_set": label,
            "split": "Validation",
            **compute_metrics(y_val, val_prob, val_pred),
        })
        val_curves[label] = val_prob

    results_df = pd.DataFrame(rows)
    results_df.to_csv(METRICS_CSV_PATH, index=False)

    # Plot PR & ROC curves on Validation set
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, val_prob in val_curves.items():
        prec, rec, _ = precision_recall_curve(y_val, val_prob)
        ap = average_precision_score(y_val, val_prob)
        axes[0].plot(rec, prec, label=f"LogReg {label} (PR-AUC={ap:.4f})")

        fpr, tpr, _ = roc_curve(y_val, val_prob)
        roc_val = roc_auc_score(y_val, val_prob)
        axes[1].plot(fpr, tpr, label=f"LogReg {label} (ROC-AUC={roc_val:.4f})")

    axes[0].axhline(y_val.mean(), linestyle="--", color="gray", label=f"No-Skill ({y_val.mean():.3f})")
    axes[0].set_title("Validation Precision-Recall Curve (Baselines)")
    axes[0].set_xlabel("Recall (Phishing)")
    axes[0].set_ylabel("Precision (Phishing)")
    axes[0].legend(loc="lower left")

    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].axvline(0.01, linestyle=":", color="red", label="FPR = 1% Target")
    axes[1].set_title("Validation ROC Curve (Baselines)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "week2_baseline_pr_roc.png", dpi=150)
    plt.close(fig)

    # Plot Calibration Curve on Validation set
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    for label, val_prob in val_curves.items():
        prob_true, prob_pred = calibration_curve(y_val, val_prob, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_val, val_prob)
        ax.plot(prob_pred, prob_true, marker="o", label=f"LogReg {label} (Brier={brier:.4f})")
    ax.set_title("Validation Probability Calibration Curve (Baselines)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (Phishing)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "week2_baseline_calibration.png", dpi=150)
    plt.close(fig)

    # Write Markdown Summary (without requiring optional tabulate dependency)
    headers = list(results_df.columns)
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in results_df.iterrows():
        table_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    md_lines = [
        "# Week 2 Baseline Evaluation Summary",
        "",
        "Note: Held-out Test set (15%) remains untouched until final Week 4 evaluation.",
        "",
        *table_lines,
    ]
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return results_df


if __name__ == "__main__":
    df_res = run_baselines()
    print(df_res.to_string(index=False))
