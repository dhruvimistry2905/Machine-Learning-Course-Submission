"""M3: AutoML Pipeline (v0.1) & Hyperparameter Optimization.

Owner: Joseph RAYAR (Module M3)
Addresses Week 2 baseline limitations (linearity & collinearity) by benchmarking
standard course classifiers (Decision Tree, k-NN, Calibrated Kernel-Approximated SVM,
and Random Forest) with domain-grouped CV tuning inside leakage-free Pipelines.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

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

METRICS_CSV_PATH = PROJECT_ROOT / "report" / "week3_automl_v01_metrics.csv"
SUMMARY_MD_PATH = PROJECT_ROOT / "report" / "week3_automl_v01_summary.md"
BEST_PARAMS_JSON_PATH = PROJECT_ROOT / "report" / "week3_automl_best_params.json"


def tune_model_on_cv(
    name: str,
    candidate_builders: list[tuple[dict, callable]],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict, Pipeline, np.ndarray]:
    """Select best hyperparameters using 5-fold domain-grouped CV PR-AUC on df_train."""
    best_score = -1.0
    best_params = {}
    best_oof_prob = None
    best_builder = None

    for params, builder in candidate_builders:
        pipe = builder(params)
        oof_prob = cross_val_predict(
            pipe, X_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=1
        )[:, 1]
        score = compute_metrics(y_train, oof_prob, (oof_prob >= 0.5).astype(int))["pr_auc"]
        if score > best_score:
            best_score = score
            best_params = params
            best_oof_prob = oof_prob
            best_builder = builder

    final_pipe = best_builder(best_params)
    final_pipe.fit(X_train, y_train)
    return best_params, final_pipe, best_oof_prob


def run_automl_v01() -> pd.DataFrame:
    """Run AutoML v0.1 hyperparameter tuning and evaluation across feature tracks."""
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
    best_params_record = {}

    for track_label, num_c, cat_c in tracks:
        use_cols = num_c + cat_c
        X_train = df_train[use_cols]
        X_val = df_val[use_cols]
        best_params_record[track_label] = {}

        # 1. Decision Tree (tuned depth & min_samples_leaf)
        dt_candidates = [
            (
                {"max_depth": d, "min_samples_leaf": m},
                lambda p, nc=num_c, cc=cat_c: Pipeline([
                    ("prep", build_preprocessor(nc, cc, scale_numeric=False)),
                    ("clf", DecisionTreeClassifier(
                        max_depth=p["max_depth"],
                        min_samples_leaf=p["min_samples_leaf"],
                        random_state=RANDOM_STATE,
                    )),
                ]),
            )
            for d, m in [(8, 20), (14, 10), (20, 5)]
        ]

        # 2. k-NN (only on compact numeric tracks; brute-force BLAS is much faster than 21D trees)
        knn_candidates = []
        if not cat_c:
            knn_candidates = [
                (
                    {"n_neighbors": k, "weights": "distance"},
                    lambda p, nc=num_c, cc=cat_c: Pipeline([
                        ("prep", build_preprocessor(nc, cc, scale_numeric=True)),
                        ("clf", KNeighborsClassifier(
                            n_neighbors=p["n_neighbors"],
                            weights=p["weights"],
                            algorithm="brute",
                            n_jobs=-1,
                        )),
                    ]),
                )
                for k in [7, 15]
            ]

        # 3. Calibrated RBF-Kernel Approximated SVM (Nystroem + Primal LinearSVC + Platt Scaling)
        # Exact RBF SVC is O(n^3) on 164k rows; Nystroem + dual=False LinearSVC scales linearly in n.
        svm_candidates = [
            (
                {"n_components": 150, "gamma": g, "C": c_val},
                lambda p, nc=num_c, cc=cat_c: Pipeline([
                    ("prep", build_preprocessor(nc, cc, scale_numeric=True)),
                    ("nystroem", Nystroem(
                        kernel="rbf",
                        gamma=p["gamma"],
                        n_components=p["n_components"],
                        random_state=RANDOM_STATE,
                    )),
                    ("clf", CalibratedClassifierCV(
                        LinearSVC(C=p["C"], dual=False, random_state=RANDOM_STATE, max_iter=1500),
                        cv=3,
                        method="sigmoid",
                    )),
                ]),
            )
            for g, c_val in [(0.02, 1.0), (0.05, 3.0)]
        ]

        # 4. Random Forest (tuned n_estimators & max_depth)
        rf_candidates = [
            (
                {"n_estimators": 150, "max_depth": d, "min_samples_leaf": m},
                lambda p, nc=num_c, cc=cat_c: Pipeline([
                    ("prep", build_preprocessor(nc, cc, scale_numeric=False)),
                    ("clf", RandomForestClassifier(
                        n_estimators=p["n_estimators"],
                        max_depth=p["max_depth"],
                        min_samples_leaf=p["min_samples_leaf"],
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    )),
                ]),
            )
            for d, m in [(16, 3), (None, 2)]
        ]

        model_specs = [
            ("Decision Tree (Tuned)", dt_candidates),
            ("Nystroem RBF-SVM (Calibrated)", svm_candidates),
            ("Random Forest (Tuned)", rf_candidates),
        ]
        if knn_candidates:
            model_specs.insert(1, ("k-NN (Distance-Weighted)", knn_candidates))

        for model_name, candidates in model_specs:
            t0 = time.perf_counter()
            best_p, fitted_pipe, oof_prob = tune_model_on_cv(
                model_name, candidates, X_train, y_train, cv_folds
            )
            elapsed = round(time.perf_counter() - t0, 2)
            best_params_record[track_label][model_name] = {
                "best_params": best_p,
                "tune_fit_seconds": elapsed,
            }

            oof_pred = (oof_prob >= 0.5).astype(int)
            rows.append({
                "model": model_name,
                "feature_set": track_label,
                "split": "Train 5-Fold CV",
                **compute_metrics(y_train, oof_prob, oof_pred),
            })

            val_prob = fitted_pipe.predict_proba(X_val)[:, 1]
            val_pred = (val_prob >= 0.5).astype(int)
            rows.append({
                "model": model_name,
                "feature_set": track_label,
                "split": "Validation",
                **compute_metrics(y_val, val_prob, val_pred),
            })
            print(
                f"[{track_label}] {model_name} ({elapsed}s) -> "
                f"Val PR-AUC={rows[-1]['pr_auc']:.5f}, F1={rows[-1]['f1_phishing']:.5f}, "
                f"Rec@1%FPR={rows[-1]['recall_at_fpr_1pct']:.5f}, Brier={rows[-1]['brier_score']:.5f}",
                flush=True,
            )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(METRICS_CSV_PATH, index=False)
    with open(BEST_PARAMS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(best_params_record, f, indent=2)

    write_markdown_table(
        results_df,
        "Week 3 AutoML v0.1 Benchmark Results",
        "Note: Tuned via 5-fold domain-grouped CV on Train (164,658 rows) and evaluated on Validation (35,963 rows). Test split remains locked.",
        SUMMARY_MD_PATH,
    )
    return results_df


if __name__ == "__main__":
    run_automl_v01()
