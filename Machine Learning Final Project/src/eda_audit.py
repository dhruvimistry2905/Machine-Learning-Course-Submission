"""M2: Exploratory Data Analysis (EDA) & Structural Shortcut-Bias Audit.

Owner: Dhruvi Mistry (Module M2)
Note: All distribution, correlation, and shortcut-bias statistics are computed
strictly on the Training split to prevent validation/test data leakage.
"""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_prep import (
    PROJECT_ROOT,
    get_feature_sets,
    load_and_audit_raw_data,
    make_group_aware_split,
)

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
SUMMARY_MD_PATH = PROJECT_ROOT / "report" / "week2_eda_summary.md"
SUMMARY_JSON_PATH = PROJECT_ROOT / "report" / "week2_eda_summary.json"


def run_eda_audit() -> dict:
    """Run training-only EDA, collinearity check, and shortcut-bias audit."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_audit_raw_data()
    full_num_cols, cat_cols, url_cols = get_feature_sets(df)
    train_idx, val_idx, test_idx = make_group_aware_split(df)

    df_train = df.iloc[train_idx].copy()
    df_val = df.iloc[val_idx].copy()
    df_test = df.iloc[test_idx].copy()

    # 1. Split & Domain Integrity Stats
    domain_counts = df["Domain"].value_counts()
    multi_url_domains = int((domain_counts > 1).sum())

    split_stats = {
        "total_rows": int(len(df)),
        "total_numeric_features": len(full_num_cols),
        "categorical_features": cat_cols,
        "url_only_features": len(url_cols),
        "missing_values": int(df.isna().sum().sum()),
        "unique_domains": int(df["Domain"].nunique()),
        "domains_with_multiple_urls": multi_url_domains,
        "train_rows": int(len(df_train)),
        "val_rows": int(len(df_val)),
        "test_rows": int(len(df_test)),
        "train_phishing_rate": float(df_train["target"].mean()),
        "val_phishing_rate": float(df_val["target"].mean()),
        "test_phishing_rate": float(df_test["target"].mean()),
    }

    # 2. Training-set feature correlations with target & collinearity
    corr_matrix = df_train[full_num_cols].corr(numeric_only=True)
    target_corr = df_train[full_num_cols].corrwith(df_train["target"]).sort_values(key=np.abs, ascending=False)

    # Identify highly collinear pairs (|r| > 0.85)
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    collinear_pairs = []
    for col in upper.columns:
        high_rows = upper.index[upper[col].abs() > 0.85].tolist()
        for row in high_rows:
            collinear_pairs.append({
                "feature_a": row,
                "feature_b": col,
                "pearson_r": round(float(upper.loc[row, col]), 4),
            })
    collinear_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # 3. Structural Shortcut-Bias Audit (Training Set Only)
    has_www = df_train["URL"].astype(str).str.contains(r"://www\.", regex=True, na=False)
    shortcut_stats = {
        "www_prefix_rate_legit": float(has_www[df_train["target"] == 0].mean()),
        "www_prefix_rate_phishing": float(has_www[df_train["target"] == 1].mean()),
        "https_rate_legit": float(df_train.loc[df_train["target"] == 0, "IsHTTPS"].mean()),
        "https_rate_phishing": float(df_train.loc[df_train["target"] == 1, "IsHTTPS"].mean()),
        "url_similarity_mean_legit": float(df_train.loc[df_train["target"] == 0, "URLSimilarityIndex"].mean()),
        "url_similarity_mean_phishing": float(df_train.loc[df_train["target"] == 1, "URLSimilarityIndex"].mean()),
    }

    # 4. Plot 1: Class Distribution Across Splits
    fig, ax = plt.subplots(figsize=(7, 4))
    split_df = pd.DataFrame({
        "Split": ["Train (70%)", "Validation (15%)", "Test (15%)"],
        "Legitimate (0)": [
            int((df_train["target"] == 0).sum()),
            int((df_val["target"] == 0).sum()),
            int((df_test["target"] == 0).sum()),
        ],
        "Phishing (1)": [
            int((df_train["target"] == 1).sum()),
            int((df_val["target"] == 1).sum()),
            int((df_test["target"] == 1).sum()),
        ],
    })
    split_df.set_index("Split").plot(kind="bar", stacked=True, ax=ax, color=["#2b5c8f", "#c94c4c"])
    ax.set_title("Group-Aware Stratified Split Class Distribution (Grouped by Domain)")
    ax.set_ylabel("Number of URLs")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "week2_class_balance.png", dpi=150)
    plt.close(fig)

    # 5. Plot 2: Top 20 Features Correlated with Phishing Target (Train Only)
    top20 = target_corr.head(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#c94c4c" if v > 0 else "#2b5c8f" for v in top20.values]
    top20.iloc[::-1].plot(kind="barh", ax=ax, color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top 20 Features Correlated with Phishing Target (Train Split Only)")
    ax.set_xlabel("Pearson Correlation with Target (1 = Phishing)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "week2_correlation_top20.png", dpi=150)
    plt.close(fig)

    # 6. Plot 3: Shortcut-Bias Audit (URLSimilarityIndex & IsHTTPS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    legit_sim = df_train.loc[df_train["target"] == 0, "URLSimilarityIndex"]
    phish_sim = df_train.loc[df_train["target"] == 1, "URLSimilarityIndex"]
    axes[0].hist(
        phish_sim,
        bins=40,
        density=True,
        alpha=0.75,
        color="#c94c4c",
        label="Phishing (1)",
    )
    axes[0].axvline(
        float(legit_sim.mean()),
        color="#2b5c8f",
        linewidth=2.5,
        linestyle="--",
        label=f"Legitimate (0): 100% at {legit_sim.mean():.1f} (0 var)",
    )
    axes[0].set_title("URLSimilarityIndex Distribution by Class (Train)")
    axes[0].set_xlabel("URLSimilarityIndex")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper left")

    rate_df = pd.DataFrame({
        "Indicator": ["Has 'www.' Prefix", "Uses HTTPS (IsHTTPS=1)"],
        "Legitimate (0)": [shortcut_stats["www_prefix_rate_legit"], shortcut_stats["https_rate_legit"]],
        "Phishing (1)": [shortcut_stats["www_prefix_rate_phishing"], shortcut_stats["https_rate_phishing"]],
    }).set_index("Indicator")
    rate_df.plot(kind="bar", ax=axes[1], color=["#2b5c8f", "#c94c4c"])
    axes[1].set_title("Structural Shortcut Indicators (Train)")
    axes[1].set_ylabel("Proportion")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "week2_shortcut_bias_audit.png", dpi=150)
    plt.close(fig)

    results = {
        "split_stats": split_stats,
        "shortcut_stats": shortcut_stats,
        "top15_target_correlations": {k: round(float(v), 4) for k, v in target_corr.head(15).items()},
        "collinear_pairs_gt_085": collinear_pairs[:20],
    }

    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    md_lines = [
        "# Week 2 EDA & Structural Shortcut-Bias Summary (Train Split Only)",
        "",
        "## 1. Dataset & Group-Aware Split Integrity",
        f"- **Total instances**: {split_stats['total_rows']:,} | **Missing values**: {split_stats['missing_values']}",
        f"- **Features**: {split_stats['total_numeric_features']} numeric + {len(split_stats['categorical_features'])} categorical (`TLD`) full features ({split_stats['url_only_features']} URL-only lexical features)",
        f"- **Unique Domains**: {split_stats['unique_domains']:,} ({split_stats['domains_with_multiple_urls']:,} domains appear multiple times)",
        f"- **Train / Val / Test rows**: {split_stats['train_rows']:,} / {split_stats['val_rows']:,} / {split_stats['test_rows']:,}",
        f"- **Phishing prevalence (Train / Val / Test)**: {split_stats['train_phishing_rate']:.4f} / {split_stats['val_phishing_rate']:.4f} / {split_stats['test_phishing_rate']:.4f}",
        "",
        "## 2. Structural Shortcut-Bias Audit (Train Split)",
        f"- `www.` prefix rate — Legitimate: **{shortcut_stats['www_prefix_rate_legit']:.2%}** vs. Phishing: **{shortcut_stats['www_prefix_rate_phishing']:.2%}**",
        f"- `IsHTTPS == 1` rate — Legitimate: **{shortcut_stats['https_rate_legit']:.2%}** vs. Phishing: **{shortcut_stats['https_rate_phishing']:.2%}**",
        f"- Mean `URLSimilarityIndex` — Legitimate: **{shortcut_stats['url_similarity_mean_legit']:.2f}** vs. Phishing: **{shortcut_stats['url_similarity_mean_phishing']:.2f}**",
        "",
        "## 3. High Collinearity Pairs (`|r| > 0.85`, Top 10)",
    ]
    for pair in collinear_pairs[:10]:
        md_lines.append(f"- `{pair['feature_a']}` vs. `{pair['feature_b']}`: r = {pair['pearson_r']}")

    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return results


if __name__ == "__main__":
    summary = run_eda_audit()
    print(json.dumps(summary, indent=2))
