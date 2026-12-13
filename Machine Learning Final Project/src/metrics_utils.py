"""Shared preprocessing, security classification metrics, and reporting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build leakage-free ColumnTransformer for numeric and categorical features."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    transformers = [("num", num_transformer, numeric_cols)]
    if categorical_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=50,
                    sparse_output=False,
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def write_markdown_table(df: pd.DataFrame, title: str, note: str, path: Path) -> None:
    """Save a DataFrame as a clean Markdown table without optional dependencies."""
    headers = list(df.columns)
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        table_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    lines = [f"# {title}", "", note, "", *table_lines]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def get_feature_tracks(
    full_num_cols: list[str],
    cat_cols: list[str],
    url_cols: list[str],
) -> list[tuple[str, list[str], list[str]]]:
    """Return standard evaluation feature tracks for Week 2 and Week 3 experiments."""
    url_no_sim_cols = [c for c in url_cols if c != "URLSimilarityIndex"]
    return [
        ("URL-Only (No URLSimilarityIndex, 21 num)", url_no_sim_cols, []),
        ("URL-Only (22 numeric)", url_cols, []),
        (f"Full Tabular ({len(full_num_cols)} num + TLD)", full_num_cols, cat_cols),
    ]
