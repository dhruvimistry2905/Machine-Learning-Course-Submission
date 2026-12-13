"""M2: Filter, Wrapper, and Embedded Feature Selection & Stability Audit.

Owner: Dhruvi Mistry (Module M2)
All feature rankings and selections are computed strictly on df_train to prevent
validation/test leakage. Evaluates compact feature subsets on downstream classifiers
against the full feature sets across both Shortcut-Ablated URL-Only and Full Tabular tracks.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import (
    PROJECT_ROOT,
    RANDOM_STATE,
    get_feature_sets,
    load_and_audit_raw_data,
    make_group_aware_split,
    make_group_cv_folds,
)
from src.metrics_utils import compute_metrics, write_markdown_table

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
FS_CSV_PATH = PROJECT_ROOT / "report" / "week3_feature_selection.csv"
FS_SUMMARY_MD_PATH = PROJECT_ROOT / "report" / "week3_feature_selection_summary.md"
SELECTED_JSON_PATH = PROJECT_ROOT / "report" / "week3_selected_features.json"


def mrmr_select(
    X_df: pd.DataFrame,
    mi_scores: pd.Series,
    k: int,
) -> list[str]:
    """Greedy Minimum-Redundancy Maximum-Relevance selection using MI and |Pearson r|."""
    corr_abs = X_df.corr().abs().fillna(0.0)
    selected: list[str] = []
    remaining = list(X_df.columns)

    # First feature: highest Mutual Information with target
    first_feat = str(mi_scores.idxmax())
    selected.append(first_feat)
    remaining.remove(first_feat)

    while len(selected) < k and remaining:
        best_feat = None
        best_score = -np.inf
        for cand in remaining:
            redundancy = float(corr_abs.loc[cand, selected].mean())
            score = float(mi_scores[cand]) - 0.5 * redundancy
            if score > best_score:
                best_score = score
                best_feat = cand
        selected.append(best_feat)
        remaining.remove(best_feat)

    return selected


def select_features_for_track(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    top_k: int,
) -> dict:
    """Run Filter (MI + mRMR), Wrapper (RFE), and Embedded (L1 + RF) selection on df_train."""
    y_train = df_train["target"].to_numpy()
    X_train = df_train[feature_cols]

    # Deterministic stratified subsample (15k rows of df_train) for fast MI estimation
    sss = StratifiedShuffleSplit(n_splits=1, train_size=min(15000, len(df_train)), random_state=RANDOM_STATE)
    sub_idx, _ = next(sss.split(X_train, y_train))
    mi_vals = mutual_info_classif(
        X_train.iloc[sub_idx], y_train[sub_idx], random_state=RANDOM_STATE
    )
    mi_series = pd.Series(mi_vals, index=feature_cols).sort_values(ascending=False)
    mi_top = list(mi_series.head(top_k).index)
    mrmr_top = mrmr_select(X_train, mi_series, k=top_k)

    # Wrapper: RFE with L2 LogisticRegression on standardized df_train
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    rfe = RFE(
        estimator=LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_STATE),
        n_features_to_select=top_k,
        step=2,
    )
    rfe.fit(X_scaled, y_train)
    rfe_top = [col for col, keep in zip(feature_cols, rfe.support_) if keep]

    # Embedded 1: L1-Regularized Logistic Regression (Lasso via l1_ratio=1.0 for sklearn >= 1.8)
    l1_clf = LogisticRegression(
        l1_ratio=1.0, C=0.1, solver="liblinear", max_iter=500, random_state=RANDOM_STATE
    )
    l1_clf.fit(X_scaled, y_train)
    l1_series = pd.Series(np.abs(l1_clf.coef_[0]), index=feature_cols).sort_values(ascending=False)
    l1_top = list(l1_series.head(top_k).index)

    # Embedded 2: Random Forest Gini Importance
    rf_clf = RandomForestClassifier(
        n_estimators=100, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
    )
    rf_clf.fit(X_train, y_train)
    rf_series = pd.Series(rf_clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    rf_top = list(rf_series.head(top_k).index)

    # Consensus ranking by frequency across all 5 selectors
    counts: dict[str, int] = {col: 0 for col in feature_cols}
    for sel_list in [mi_top, mrmr_top, rfe_top, l1_top, rf_top]:
        for col in sel_list:
            counts[col] += 1
    consensus_top = sorted(
        feature_cols,
        key=lambda c: (counts[c], float(rf_series[c]), float(mi_series[c])),
        reverse=True,
    )[:top_k]

    return {
        "mi_scores": {k: round(float(v), 5) for k, v in mi_series.items()},
        "rf_importance": {k: round(float(v), 5) for k, v in rf_series.items()},
        "selectors": {
            "Filter_MI": mi_top,
            "Filter_mRMR": mrmr_top,
            "Wrapper_RFE": rfe_top,
            "Embedded_L1": l1_top,
            "Embedded_RF": rf_top,
            "Consensus_TopK": consensus_top,
        },
    }


def run_feature_selection() -> pd.DataFrame:
    """Run feature selection and evaluate downstream compact subsets."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_audit_raw_data()
    full_num_cols, _, url_cols = get_feature_sets(df)
    train_idx, val_idx, _ = make_group_aware_split(df)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)
    y_train = df_train["target"].to_numpy()
    y_val = df_val["target"].to_numpy()
    cv_folds = make_group_cv_folds(df_train, n_splits=5)

    url_no_sim_cols = [c for c in url_cols if c != "URLSimilarityIndex"]
    tracks = [
        ("URL-Only (No URLSimilarityIndex)", url_no_sim_cols, 12),
        ("Full Numeric (50 feats)", full_num_cols, 20),
    ]

    all_selected = {}
    eval_rows = []

    for track_name, cols, k in tracks:
        fs_res = select_features_for_track(df_train, cols, top_k=k)
        all_selected[track_name] = fs_res

        # Compare All features vs each selector's top-k subset using RandomForest
        subsets = [("All Numeric", cols)] + list(fs_res["selectors"].items())
        for sel_name, sel_cols in subsets:
            rf = RandomForestClassifier(
                n_estimators=80, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
            )
            oof_prob = cross_val_predict(
                rf, df_train[sel_cols], y_train, cv=cv_folds, method="predict_proba", n_jobs=1
            )[:, 1]
            eval_rows.append({
                "track": track_name,
                "selector": sel_name,
                "n_features": len(sel_cols),
                "split": "Train 5-Fold CV",
                **compute_metrics(y_train, oof_prob, (oof_prob >= 0.5).astype(int)),
            })

            rf.fit(df_train[sel_cols], y_train)
            val_prob = rf.predict_proba(df_val[sel_cols])[:, 1]
            eval_rows.append({
                "track": track_name,
                "selector": sel_name,
                "n_features": len(sel_cols),
                "split": "Validation",
                **compute_metrics(y_val, val_prob, (val_prob >= 0.5).astype(int)),
            })
            print(
                f"[{track_name}] {sel_name} ({len(sel_cols)} feats) -> "
                f"Val PR-AUC={eval_rows[-1]['pr_auc']:.5f}, F1={eval_rows[-1]['f1_phishing']:.5f}, "
                f"Rec@1%FPR={eval_rows[-1]['recall_at_fpr_1pct']:.5f}",
                flush=True,
            )

    # Plot Top-15 Feature Importance comparison (Shortcut-Ablated URL-Only vs Full Numeric)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (track_name, title) in zip(
        axes,
        [
            ("URL-Only (No URLSimilarityIndex)", "Shortcut-Ablated URL-Only: Top 12 RF Importance"),
            ("Full Numeric (50 feats)", "Full Numeric: Top 15 RF Importance"),
        ],
    ):
        imp_dict = all_selected[track_name]["rf_importance"]
        top_items = list(imp_dict.items())[: (12 if "URL-Only" in track_name else 15)]
        names = [x[0] for x in top_items][::-1]
        vals = [x[1] for x in top_items][::-1]
        ax.barh(names, vals, color="#6b1d45")
        ax.set_title(title)
        ax.set_xlabel("Random Forest Impurity Importance (Train Split)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "week3_feature_selection.png", dpi=150)
    plt.close(fig)

    results_df = pd.DataFrame(eval_rows)
    results_df.to_csv(FS_CSV_PATH, index=False)
    with open(SELECTED_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_selected, f, indent=2)

    write_markdown_table(
        results_df,
        "Week 3 Feature Selection Evaluation (Filter, Wrapper, Embedded)",
        "Note: Feature selection performed strictly on df_train; evaluated with RandomForest (120 trees, max_depth=16).",
        FS_SUMMARY_MD_PATH,
    )
    return results_df


if __name__ == "__main__":
    run_feature_selection()
