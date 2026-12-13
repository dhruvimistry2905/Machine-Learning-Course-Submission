"""Week 4 Final Evaluation: Test Set Metrics, 95% Bootstrap CIs, Error Analysis & SHAP.

Owners:
  - Joseph RAYAR (M1 & M3): Held-out Test evaluation, 95% bootstrap CIs, calibration & error analysis
  - Dhruvi Mistry (M2 & M4): SHAP threat-indicator interpretability for SOC analysts
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.advanced_models import detect_xgb_device, fit_predict_tabular_resnet
from src.data_prep import (
    PROJECT_ROOT,
    RANDOM_STATE,
    get_feature_sets,
    load_and_audit_raw_data,
    make_group_aware_split,
    make_group_cv_folds,
)
from src.metrics_utils import (
    build_preprocessor,
    compute_metrics,
    get_feature_tracks,
    recall_at_max_fpr,
    write_markdown_table,
)

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
TEST_CI_CSV_PATH = PROJECT_ROOT / "report" / "week4_test_metrics_with_ci.csv"
TEST_SUMMARY_MD_PATH = PROJECT_ROOT / "report" / "week4_test_summary.md"
ERROR_JSON_PATH = PROJECT_ROOT / "report" / "week4_error_analysis.json"
SHAP_JSON_PATH = PROJECT_ROOT / "report" / "week4_shap_top_features.json"


def _single_bootstrap_metrics(y_true: np.ndarray, y_prob: np.ndarray, idx: np.ndarray) -> tuple[float, float, float, float, float]:
    yt = y_true[idx]
    yp = y_prob[idx]
    yhat = (yp >= 0.5).astype(int)
    return (
        float(average_precision_score(yt, yp)),
        float(f1_score(yt, yhat, pos_label=1, zero_division=0)),
        float(recall_at_max_fpr(yt, yp, max_fpr=0.01)),
        float(roc_auc_score(yt, yp)),
        float(brier_score_loss(yt, yp)),
    )


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict:
    """Compute point estimates and 95% bootstrap percentile CIs on Test predictions."""
    y_pred = (y_prob >= 0.5).astype(int)
    point = compute_metrics(y_true, y_prob, y_pred)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    indices = [rng.integers(0, n, size=n) for _ in range(n_boot)]

    boot_res = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_single_bootstrap_metrics)(y_true, y_prob, idx) for idx in indices
    )
    arr = np.asarray(boot_res, dtype=np.float64)

    metric_keys = ["pr_auc", "f1_phishing", "recall_at_fpr_1pct", "roc_auc", "brier_score"]
    out = dict(point)
    for col_i, key in enumerate(metric_keys):
        lo, hi = np.percentile(arr[:, col_i], [2.5, 97.5])
        out[f"{key}_ci95"] = f"[{lo:.5f}, {hi:.5f}]"
    return out


def analyze_errors(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
) -> dict:
    """Run quantitative False Positive / False Negative audit on Shortcut-Ablated URL-Only."""
    audit = {}
    inspect_cols = ["IsHTTPS", "URLLength", "DomainLength", "NoOfSubDomain", "DegitRatioInURL", "SpacialCharRatioInURL"]

    for name in ["L2 Logistic Regression", "XGBoost (Tuned)", "Stacking Ensemble (LR+RF+LGBM+XGB)"]:
        if name not in probs_by_model:
            continue
        yp = probs_by_model[name]
        yhat = (yp >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, yhat).ravel()

        fn_mask = (y_test == 1) & (yhat == 0)
        tp_mask = (y_test == 1) & (yhat == 1)
        fp_mask = (y_test == 0) & (yhat == 1)
        tn_mask = (y_test == 0) & (yhat == 0)

        audit[name] = {
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "fn_https_rate": round(float(df_test.loc[fn_mask, "IsHTTPS"].mean()), 4) if fn > 0 else 0.0,
            "tp_https_rate": round(float(df_test.loc[tp_mask, "IsHTTPS"].mean()), 4),
            "fn_mean_profile": {c: round(float(df_test.loc[fn_mask, c].mean()), 4) for c in inspect_cols} if fn > 0 else {},
            "tp_mean_profile": {c: round(float(df_test.loc[tp_mask, c].mean()), 4) for c in inspect_cols},
            "fp_mean_profile": {c: round(float(df_test.loc[fp_mask, c].mean()), 4) for c in inspect_cols} if fp > 0 else {},
            "tn_mean_profile": {c: round(float(df_test.loc[tn_mask, c].mean()), 4) for c in inspect_cols},
        }
    return audit


def run_week4_evaluation() -> pd.DataFrame:
    """Execute held-out Test evaluation, 95% bootstrap CIs, error analysis, and SHAP."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    xgb_device = detect_xgb_device()
    print(f"Week 4 Final Evaluation | XGBoost device: {xgb_device}", flush=True)

    df = load_and_audit_raw_data()
    full_num_cols, cat_cols, url_cols = get_feature_sets(df)
    train_idx, val_idx, test_idx = make_group_aware_split(df)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    y_train = df_train["target"].to_numpy()
    y_val = df_val["target"].to_numpy()
    y_test = df_test["target"].to_numpy()
    cv_folds = make_group_cv_folds(df_train, n_splits=5)

    tracks = get_feature_tracks(full_num_cols, cat_cols, url_cols)
    rows = []

    ablation_test_probs: dict[str, np.ndarray] = {}
    shap_summary: dict[str, dict] = {}
    shap_plot_data: list[tuple[str, np.ndarray, list[str]]] = []

    # 1. Dummy Majority-Class Floor on Test
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(df_train[url_cols], y_train)
    dummy_prob = dummy.predict_proba(df_test[url_cols])[:, 1]
    rows.append({
        "model": "Dummy Majority-Class",
        "feature_set": "N/A",
        **bootstrap_ci(y_test, dummy_prob, n_boot=1000),
    })

    for track_label, num_c, cat_c in tracks:
        use_cols = num_c + cat_c
        X_train = df_train[use_cols]
        X_val = df_val[use_cols]
        X_test = df_test[use_cols]

        lr_pipe = Pipeline([
            ("prep", build_preprocessor(num_c, cat_c, scale_numeric=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ])
        rf_pipe = Pipeline([
            ("prep", build_preprocessor(num_c, cat_c, scale_numeric=False)),
            ("clf", RandomForestClassifier(
                n_estimators=150, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
            )),
        ])
        lgbm_pipe = Pipeline([
            ("prep", build_preprocessor(num_c, cat_c, scale_numeric=False)),
            ("clf", LGBMClassifier(
                n_estimators=300,
                learning_rate=0.06,
                num_leaves=63,
                subsample_for_bin=50000,
                colsample_bytree=0.8,
                subsample=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            )),
        ])
        xgb_pipe = Pipeline([
            ("prep", build_preprocessor(num_c, cat_c, scale_numeric=False)),
            ("clf", XGBClassifier(
                n_estimators=300,
                learning_rate=0.06,
                max_depth=6,
                colsample_bytree=0.8,
                subsample=0.8,
                eval_metric="logloss",
                tree_method="hist",
                device=xgb_device,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])

        oof_preds = {}
        test_preds = {}
        for key, name, pipe in [
            ("lr", "L2 Logistic Regression", lr_pipe),
            ("rf", "Random Forest (Tuned)", rf_pipe),
            ("lgbm", "LightGBM (Tuned)", lgbm_pipe),
            ("xgb", "XGBoost (Tuned)", xgb_pipe),
        ]:
            t0 = time.perf_counter()
            oof_preds[key] = cross_val_predict(
                pipe, X_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=1
            )[:, 1]
            pipe.fit(X_train, y_train)
            test_prob = pipe.predict_proba(X_test)[:, 1]
            test_preds[key] = test_prob

            ci_row = bootstrap_ci(y_test, test_prob, n_boot=1000)
            rows.append({"model": name, "feature_set": track_label, **ci_row})
            if "No URLSimilarityIndex" in track_label:
                ablation_test_probs[name] = test_prob
            print(
                f"[{track_label}] {name} ({time.perf_counter()-t0:.1f}s) -> "
                f"Test PR-AUC={ci_row['pr_auc']:.5f} {ci_row['pr_auc_ci95']}, "
                f"F1={ci_row['f1_phishing']:.5f} {ci_row['f1_phishing_ci95']}, "
                f"Brier={ci_row['brier_score']:.5f}",
                flush=True,
            )

        # Stacking Ensemble (fit meta-learner on domain-grouped OOF predictions)
        X_meta_train = np.column_stack([oof_preds["lr"], oof_preds["rf"], oof_preds["lgbm"], oof_preds["xgb"]])
        X_meta_test = np.column_stack([test_preds["lr"], test_preds["rf"], test_preds["lgbm"], test_preds["xgb"]])
        meta_clf = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_STATE)
        meta_clf.fit(X_meta_train, y_train)
        stack_test_prob = meta_clf.predict_proba(X_meta_test)[:, 1]

        stack_name = "Stacking Ensemble (LR+RF+LGBM+XGB)"
        stack_ci = bootstrap_ci(y_test, stack_test_prob, n_boot=1000)
        rows.append({"model": stack_name, "feature_set": track_label, **stack_ci})
        if "No URLSimilarityIndex" in track_label:
            ablation_test_probs[stack_name] = stack_test_prob
        print(
            f"[{track_label}] {stack_name} -> "
            f"Test PR-AUC={stack_ci['pr_auc']:.5f} {stack_ci['pr_auc_ci95']}, "
            f"F1={stack_ci['f1_phishing']:.5f} {stack_ci['f1_phishing_ci95']}",
            flush=True,
        )

        # TabularResNet (single final fit on Train with Val early-stopping, evaluated on Test)
        t0 = time.perf_counter()
        resnet_test_prob = fit_predict_tabular_resnet(
            X_train, y_train, X_val, y_val, X_test, num_c, cat_c, epochs=16, batch_size=2048
        )
        resnet_ci = bootstrap_ci(y_test, resnet_test_prob, n_boot=1000)
        rows.append({"model": "TabularResNet (Deep Learning)", "feature_set": track_label, **resnet_ci})
        if "No URLSimilarityIndex" in track_label:
            ablation_test_probs["TabularResNet (Deep Learning)"] = resnet_test_prob
        print(
            f"[{track_label}] TabularResNet ({time.perf_counter()-t0:.1f}s) -> "
            f"Test PR-AUC={resnet_ci['pr_auc']:.5f} {resnet_ci['pr_auc_ci95']}, "
            f"F1={resnet_ci['f1_phishing']:.5f} {resnet_ci['f1_phishing_ci95']}",
            flush=True,
        )

        # SHAP Interpretability on LightGBM (exact fast C++ TreeSHAP over 2,000 stratified Test samples)
        if "No URLSimilarityIndex" in track_label or "Full Tabular" in track_label:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=2000, random_state=RANDOM_STATE)
            sub_idx, _ = next(sss.split(X_test, y_test))
            X_shap_raw = X_test.iloc[sub_idx]
            prep_fitted = lgbm_pipe.named_steps["prep"]
            X_shap_trans = prep_fitted.transform(X_shap_raw)
            feat_names = list(prep_fitted.get_feature_names_out())
            clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feat_names]

            explainer = shap.TreeExplainer(lgbm_pipe.named_steps["clf"])
            shap_vals = explainer.shap_values(X_shap_trans)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            mean_abs = np.abs(shap_vals).mean(axis=0)
            order = np.argsort(mean_abs)[::-1][:12]

            shap_summary[track_label] = {
                clean_names[i]: round(float(mean_abs[i]), 5) for i in order
            }
            shap_plot_data.append((track_label, mean_abs, clean_names))

    # Save Test Metrics + 95% CIs
    res_df = pd.DataFrame(rows)
    res_df.to_csv(TEST_CI_CSV_PATH, index=False)
    write_markdown_table(
        res_df,
        "Week 4 Final Held-Out Test Evaluation (35,174 URLs, 95% Bootstrap CIs)",
        "Note: Computed with 1,000 bootstrap resamples (random_state=42) on the held-out domain-grouped Test set.",
        TEST_SUMMARY_MD_PATH,
    )

    # Save SHAP Top Features JSON & Plot
    with open(SHAP_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(shap_summary, f, indent=2)

    if len(shap_plot_data) == 2:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        for ax, (t_lbl, mean_abs, f_names) in zip(axes, shap_plot_data):
            order = np.argsort(mean_abs)[::-1][:12][::-1]
            ax.barh([f_names[i] for i in order], [mean_abs[i] for i in order], color="#6b1d45")
            short_title = "Shortcut-Ablated URL-Only: Top 12 SHAP" if "No URLSimilarityIndex" in t_lbl else "Full Tabular: Top 12 SHAP"
            ax.set_title(short_title, fontsize=11)
            ax.set_xlabel("Mean |SHAP Value| (Impact on Phishing Log-Odds)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "week4_shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Error Analysis on Shortcut-Ablated URL-Only
    err_audit = analyze_errors(df_test, y_test, ablation_test_probs)
    with open(ERROR_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(err_audit, f, indent=2)

    # Plot Confusion Matrices (LogReg vs Stacking) & Test Calibration/PR
    if "L2 Logistic Regression" in ablation_test_probs and "Stacking Ensemble (LR+RF+LGBM+XGB)" in ablation_test_probs:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax, m_name in zip(axes, ["L2 Logistic Regression", "Stacking Ensemble (LR+RF+LGBM+XGB)"]):
            cm = confusion_matrix(y_test, (ablation_test_probs[m_name] >= 0.5).astype(int))
            im = ax.imshow(cm, cmap="RdPu")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Legit", "Pred Phish"])
            ax.set_yticklabels(["True Legit", "True Phish"])
            ax.set_title(f"{m_name}\n(Shortcut-Ablated Test Set)", fontsize=10)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center",
                            color="white" if cm[r, c] > cm.max() / 2 else "#111827", fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "week4_confusion_error_analysis.png", dpi=150)
        plt.close(fig)

    # Plot Test PR & Calibration curves on Shortcut-Ablated URL-Only
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for m_name in ["L2 Logistic Regression", "LightGBM (Tuned)", "XGBoost (Tuned)", "Stacking Ensemble (LR+RF+LGBM+XGB)", "TabularResNet (Deep Learning)"]:
        if m_name not in ablation_test_probs:
            continue
        yp = ablation_test_probs[m_name]
        prec, rec, _ = precision_recall_curve(y_test, yp)
        ap = average_precision_score(y_test, yp)
        axes[0].plot(rec, prec, label=f"{m_name} ({ap:.5f})")

        prob_true, prob_pred = calibration_curve(y_test, yp, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_test, yp)
        axes[1].plot(prob_pred, prob_true, marker="o", label=f"{m_name} ({brier:.5f})")

    axes[0].set_xlim(0.95, 1.001)
    axes[0].set_ylim(0.95, 1.001)
    axes[0].set_title("Held-Out Test Zoomed PR Curve (Ablated URL-Only)")
    axes[0].set_xlabel("Recall (Phishing)")
    axes[0].set_ylabel("Precision (Phishing)")
    axes[0].legend(loc="lower left", fontsize=7.5)

    axes[1].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    axes[1].set_title("Held-Out Test Calibration Curve (Ablated URL-Only)")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Fraction of Positives")
    axes[1].legend(loc="upper left", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "week4_test_calibration_and_pr.png", dpi=150)
    plt.close(fig)

    return res_df


if __name__ == "__main__":
    run_week4_evaluation()
