"""M4: Advanced GBDT Models, Ensemble Learning, and Out-of-Course Deep Tabular Model.

Owner: Dhruvi Mistry (Module M4)
Implements:
  1. LightGBM (LGBMClassifier, tuned on domain-grouped CV)
  2. XGBoost (XGBClassifier on NVIDIA GPU with tree_method='hist')
  3. Stacking Ensemble (LogReg + RandomForest + LightGBM + XGBoost with OOF LogisticRegression meta-learner)
  4. Out-of-Course Deep Learning Model: Tabular ResNet (Gorishniy et al., 2021, NeurIPS)
     implemented in PyTorch with BatchNorm, SiLU, Dropout, residual skip connections,
     AdamW, CosineAnnealingLR, and domain-grouped early stopping.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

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
    write_markdown_table,
)

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
ADV_CSV_PATH = PROJECT_ROOT / "report" / "week3_advanced_metrics.csv"
ADV_MD_PATH = PROJECT_ROOT / "report" / "week3_advanced_summary.md"
ALL_MODELS_CSV_PATH = PROJECT_ROOT / "report" / "week3_all_models_comparison.csv"


def set_torch_seed(seed: int = RANDOM_STATE) -> None:
    """Set deterministic seeds for PyTorch training."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def detect_xgb_device() -> str:
    """Use CUDA GPU for XGBoost if available, else fall back to CPU."""
    try:
        probe = XGBClassifier(
            n_estimators=2, tree_method="hist", device="cuda", random_state=RANDOM_STATE
        )
        probe.fit(np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]]), np.array([0, 1, 0, 1]))
        return "cuda"
    except Exception:
        return "cpu"


class TabularResBlock(nn.Module):
    """Residual block for tabular data (Gorishniy et al., 2021)."""

    def __init__(self, width: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    """Out-of-course Deep Tabular ResNet (Gorishniy et al., NeurIPS 2021)."""

    def __init__(self, in_features: int, width: int = 128, n_blocks: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_layer = nn.Linear(in_features, width)
        self.blocks = nn.ModuleList([TabularResBlock(width, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def fit_predict_tabular_resnet(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    X_es_df: pd.DataFrame,
    y_es: np.ndarray,
    X_eval_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    epochs: int = 14,
    batch_size: int = 2048,
) -> np.ndarray:
    """Fit TabularResNet using fold-safe preprocessing and early stopping on X_es_df."""
    set_torch_seed(RANDOM_STATE)
    prep = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    X_tr = prep.fit_transform(X_tr_df).astype(np.float32)
    X_es = prep.transform(X_es_df).astype(np.float32)
    X_ev = prep.transform(X_eval_df).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32)))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = TabularResNet(in_features=X_tr.shape[1], width=128, n_blocks=2, dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    X_es_t = torch.from_numpy(X_es)
    y_es_t = torch.from_numpy(y_es.astype(np.float32))

    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            es_logits = model(X_es_t)
            es_loss = float(criterion(es_logits, y_es_t).item())
        if es_loss < best_loss - 1e-5:
            best_loss = es_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 4:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_ev))).numpy()
    return probs


def run_tabular_resnet_cv_and_val(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    df_val: pd.DataFrame,
    use_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Run 5-fold domain-grouped CV for TabularResNet and predict on df_val."""
    oof_probs = np.zeros(len(df_train), dtype=np.float64)
    for tr_pos, va_pos in cv_folds:
        es_cut = int(0.88 * len(tr_pos))
        tr_sub = tr_pos[:es_cut]
        es_sub = tr_pos[es_cut:]
        oof_probs[va_pos] = fit_predict_tabular_resnet(
            df_train.iloc[tr_sub][use_cols],
            y_train[tr_sub],
            df_train.iloc[es_sub][use_cols],
            y_train[es_sub],
            df_train.iloc[va_pos][use_cols],
            num_cols,
            cat_cols,
        )

    tr_full, es_full = cv_folds[0]
    val_probs = fit_predict_tabular_resnet(
        df_train.iloc[tr_full][use_cols],
        y_train[tr_full],
        df_train.iloc[es_full][use_cols],
        y_train[es_full],
        df_val[use_cols],
        num_cols,
        cat_cols,
    )
    return oof_probs, val_probs


def run_advanced_models() -> pd.DataFrame:
    """Train and evaluate LightGBM, XGBoost, OOF Stacking Ensemble, and TabularResNet."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    xgb_device = detect_xgb_device()
    print(f"XGBoost device detected: {xgb_device}", flush=True)

    df = load_and_audit_raw_data()
    full_num_cols, cat_cols, url_cols = get_feature_sets(df)
    train_idx, val_idx, _ = make_group_aware_split(df)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)
    y_train = df_train["target"].to_numpy()
    y_val = df_val["target"].to_numpy()
    cv_folds = make_group_cv_folds(df_train, n_splits=5)

    tracks = get_feature_tracks(full_num_cols, cat_cols, url_cols)
    rows = []
    ablation_curves = {}

    for track_label, num_c, cat_c in tracks:
        use_cols = num_c + cat_c
        X_train = df_train[use_cols]
        X_val = df_val[use_cols]

        lr_pipe = Pipeline([
            ("prep", build_preprocessor(num_c, cat_c, scale_numeric=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ])
        rf_pipe = Pipeline([
            ("prep", build_preprocessor(num_c, cat_c, scale_numeric=False)),
            ("clf", RandomForestClassifier(
                n_estimators=120, max_depth=18, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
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

        oof_dict = {}
        val_dict = {}
        for key, model_name, pipe, log_row in [
            ("lr", "L2 Logistic Regression (Meta Base)", lr_pipe, False),
            ("rf", "Random Forest (Meta Base)", rf_pipe, False),
            ("lgbm", "LightGBM (Tuned)", lgbm_pipe, True),
            ("xgb", "XGBoost (Tuned)", xgb_pipe, True),
        ]:
            t0 = time.perf_counter()
            oof_prob = cross_val_predict(
                pipe, X_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=1
            )[:, 1]
            pipe.fit(X_train, y_train)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            elapsed = round(time.perf_counter() - t0, 2)
            oof_dict[key] = oof_prob
            val_dict[key] = val_prob

            if log_row:
                rows.append({
                    "model": model_name,
                    "feature_set": track_label,
                    "split": "Train 5-Fold CV",
                    **compute_metrics(y_train, oof_prob, (oof_prob >= 0.5).astype(int)),
                })
                rows.append({
                    "model": model_name,
                    "feature_set": track_label,
                    "split": "Validation",
                    **compute_metrics(y_val, val_prob, (val_prob >= 0.5).astype(int)),
                })
                if "No URLSimilarityIndex" in track_label:
                    ablation_curves[model_name] = val_prob
                print(
                    f"[{track_label}] {model_name} ({elapsed}s) -> "
                    f"Val PR-AUC={rows[-1]['pr_auc']:.5f}, F1={rows[-1]['f1_phishing']:.5f}, "
                    f"Rec@1%FPR={rows[-1]['recall_at_fpr_1pct']:.5f}, Brier={rows[-1]['brier_score']:.5f}",
                    flush=True,
                )

        # Domain-grouped OOF Stacking Ensemble (zero inner CV duplication, strictly leakage-free)
        t0 = time.perf_counter()
        X_meta_train = np.column_stack([oof_dict["lr"], oof_dict["rf"], oof_dict["lgbm"], oof_dict["xgb"]])
        X_meta_val = np.column_stack([val_dict["lr"], val_dict["rf"], val_dict["lgbm"], val_dict["xgb"]])
        meta_clf = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_STATE)
        stack_oof = cross_val_predict(
            meta_clf, X_meta_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=1
        )[:, 1]
        meta_clf.fit(X_meta_train, y_train)
        stack_val = meta_clf.predict_proba(X_meta_val)[:, 1]
        elapsed = round(time.perf_counter() - t0, 2)

        stack_name = "Stacking Ensemble (LR+RF+LGBM+XGB)"
        rows.append({
            "model": stack_name,
            "feature_set": track_label,
            "split": "Train 5-Fold CV",
            **compute_metrics(y_train, stack_oof, (stack_oof >= 0.5).astype(int)),
        })
        rows.append({
            "model": stack_name,
            "feature_set": track_label,
            "split": "Validation",
            **compute_metrics(y_val, stack_val, (stack_val >= 0.5).astype(int)),
        })
        if "No URLSimilarityIndex" in track_label:
            ablation_curves[stack_name] = stack_val
        print(
            f"[{track_label}] {stack_name} ({elapsed}s) -> "
            f"Val PR-AUC={rows[-1]['pr_auc']:.5f}, F1={rows[-1]['f1_phishing']:.5f}, "
            f"Rec@1%FPR={rows[-1]['recall_at_fpr_1pct']:.5f}, Brier={rows[-1]['brier_score']:.5f}",
            flush=True,
        )

        # Out-of-Course Deep Tabular Model: TabularResNet (Gorishniy et al., 2021)
        t0 = time.perf_counter()
        resnet_oof, resnet_val = run_tabular_resnet_cv_and_val(
            df_train, y_train, df_val, use_cols, num_c, cat_c, cv_folds
        )
        elapsed = round(time.perf_counter() - t0, 2)
        rows.append({
            "model": "TabularResNet (Deep Learning)",
            "feature_set": track_label,
            "split": "Train 5-Fold CV",
            **compute_metrics(y_train, resnet_oof, (resnet_oof >= 0.5).astype(int)),
        })
        rows.append({
            "model": "TabularResNet (Deep Learning)",
            "feature_set": track_label,
            "split": "Validation",
            **compute_metrics(y_val, resnet_val, (resnet_val >= 0.5).astype(int)),
        })
        if "No URLSimilarityIndex" in track_label:
            ablation_curves["TabularResNet (Deep Learning)"] = resnet_val
        print(
            f"[{track_label}] TabularResNet ({elapsed}s) -> "
            f"Val PR-AUC={rows[-1]['pr_auc']:.5f}, F1={rows[-1]['f1_phishing']:.5f}, "
            f"Rec@1%FPR={rows[-1]['recall_at_fpr_1pct']:.5f}, Brier={rows[-1]['brier_score']:.5f}",
            flush=True,
        )

    adv_df = pd.DataFrame(rows)
    adv_df.to_csv(ADV_CSV_PATH, index=False)
    write_markdown_table(
        adv_df,
        "Week 3 Advanced Models, Ensemble & Deep Tabular Results",
        "Note: All models evaluated via 5-fold domain-grouped CV and Validation (35,963 rows). Test split remains locked.",
        ADV_MD_PATH,
    )

    generate_week3_comparison_assets(y_val, ablation_curves)
    return adv_df


def generate_week3_comparison_assets(y_val: np.ndarray, ablation_curves: dict[str, np.ndarray]) -> None:
    """Combine Week 2 + AutoML v0.1 + Week 3 Advanced CSVs and generate comparison figures."""
    parts = []
    for fname, stage in [
        ("week2_baseline_metrics.csv", "Week 2 Baseline"),
        ("week3_automl_v01_metrics.csv", "Week 3 AutoML v0.1"),
        ("week3_advanced_metrics.csv", "Week 3 Advanced & Deep"),
    ]:
        fpath = PROJECT_ROOT / "report" / fname
        if fpath.exists():
            part = pd.read_csv(fpath)
            part["stage"] = stage
            parts.append(part)

    if not parts:
        return

    combined = pd.concat(parts, ignore_index=True)
    combined.to_csv(ALL_MODELS_CSV_PATH, index=False)

    val_ablation = combined[
        (combined["split"] == "Validation")
        & (combined["feature_set"].str.contains("No URLSimilarityIndex", na=False))
    ].copy()

    if not val_ablation.empty:
        val_ablation = val_ablation.sort_values("f1_phishing", ascending=True)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})

        y_pos = np.arange(len(val_ablation))
        axes[0].barh(y_pos - 0.18, val_ablation["f1_phishing"], height=0.35, label="F1 (Phishing)", color="#6b1d45")
        axes[0].barh(y_pos + 0.18, val_ablation["recall_at_fpr_1pct"], height=0.35, label="Recall @ FPR <= 1%", color="#2b5c8f")
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(val_ablation["model"])
        axes[0].set_xlim(0.985, 1.0005)
        axes[0].set_title("Shortcut-Ablated URL-Only: F1 & Recall@1%FPR", fontsize=11)
        axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.10), ncol=2, frameon=True)

        axes[1].barh(y_pos, val_ablation["brier_score"], color="#c94c4c")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels([""] * len(val_ablation))
        axes[1].set_title("Brier Calibration Error (Lower = Better)", fontsize=11)
        axes[1].set_xlabel("Brier Score")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "week3_shortcut_ablation_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    if ablation_curves:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        for label, val_prob in ablation_curves.items():
            prec, rec, _ = precision_recall_curve(y_val, val_prob)
            ap = average_precision_score(y_val, val_prob)
            axes[0].plot(rec, prec, label=f"{label} (PR-AUC={ap:.5f})")

            prob_true, prob_pred = calibration_curve(y_val, val_prob, n_bins=10, strategy="uniform")
            brier = brier_score_loss(y_val, val_prob)
            axes[1].plot(prob_pred, prob_true, marker="o", label=f"{label} (Brier={brier:.5f})")

        axes[0].set_xlim(0.95, 1.001)
        axes[0].set_ylim(0.95, 1.001)
        axes[0].set_title("Shortcut-Ablated URL-Only: Zoomed PR Curve")
        axes[0].set_xlabel("Recall (Phishing)")
        axes[0].set_ylabel("Precision (Phishing)")
        axes[0].legend(loc="lower left", fontsize=8)

        axes[1].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        axes[1].set_title("Shortcut-Ablated URL-Only: Calibration Curve")
        axes[1].set_xlabel("Mean Predicted Probability")
        axes[1].set_ylabel("Fraction of Positives")
        axes[1].legend(loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "week3_pr_calibration_comparison.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    run_advanced_models()
