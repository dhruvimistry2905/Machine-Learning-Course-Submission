"""Train and export both Scheme-Agnostic and Strict-HTTPS pre-click URL models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import RANDOM_STATE, load_and_audit_raw_data, make_group_aware_split
from src.metrics_utils import compute_metrics
from web_app.url_features import (
    FEATURE_ORDER,
    SCHEME_AGNOSTIC_FEATURES,
    build_training_priors,
    extract_url_features,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "phishing_url_bundle.joblib"


def vectorize_urls(urls: list[str], priors: dict, feature_list: list[str]) -> np.ndarray:
    """Extract ordered feature matrix for a list of URLs."""
    rows = []
    for u in urls:
        try:
            feats, _ = extract_url_features(str(u), priors)
        except ValueError:
            feats = {k: 0.0 for k in feature_list}
        rows.append([feats[k] for k in feature_list])
    return np.asarray(rows, dtype=np.float32)


def train_lgbm(X_train: np.ndarray, y_train: np.ndarray) -> LGBMClassifier:
    clf = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.06,
        num_leaves=63,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_audit_raw_data()
    train_idx, _, test_idx = make_group_aware_split(df)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    y_train = df_train["target"].to_numpy()
    y_test = df_test["target"].to_numpy()

    print("Building training-only TLD & character priors...", flush=True)
    priors = build_training_priors(
        df_train["URL"].astype(str).tolist(),
        df_train["TLD"].astype(str).tolist(),
        y_train,
    )

    print("Extracting lexical features on Train and Test URLs...", flush=True)
    X_train_full = vectorize_urls(df_train["URL"].astype(str).tolist(), priors, FEATURE_ORDER)
    X_test_full = vectorize_urls(df_test["URL"].astype(str).tolist(), priors, FEATURE_ORDER)

    agnostic_idx = [FEATURE_ORDER.index(f) for f in SCHEME_AGNOSTIC_FEATURES]
    X_train_agn = X_train_full[:, agnostic_idx]
    X_test_agn = X_test_full[:, agnostic_idx]

    clf_strict = train_lgbm(X_train_full, y_train)
    clf_agnostic = train_lgbm(X_train_agn, y_train)

    strict_metrics = compute_metrics(
        y_test, clf_strict.predict_proba(X_test_full)[:, 1], clf_strict.predict(X_test_full)
    )
    agnostic_metrics = compute_metrics(
        y_test, clf_agnostic.predict_proba(X_test_agn)[:, 1], clf_agnostic.predict(X_test_agn)
    )
    print("Scheme-Agnostic (20 feats) Test Metrics:", json.dumps(agnostic_metrics), flush=True)
    print("Strict-HTTPS (21 feats) Test Metrics:   ", json.dumps(strict_metrics), flush=True)

    sample_urls = [
        "https://www.youtube.com",
        "http://www.youtube.com",
        "https://www.google.com",
        "http://192.168.1.45/paypal-login/verify.php?id=99",
        "https://secure-account-verify-apple.xyz/signin?token=abc123",
        "http://www.kuradox92.lima-city.de",
    ]
    print("\nScheme-Agnostic sanity check:", flush=True)
    for su in sample_urls:
        feats, _ = extract_url_features(su, priors)
        x_row = np.asarray([[feats[k] for k in SCHEME_AGNOSTIC_FEATURES]], dtype=np.float32)
        p = float(clf_agnostic.predict_proba(x_row)[0, 1])
        print(f"  {su:<62} -> P(Phish)={p:.4f}", flush=True)

    bundle = {
        "priors": priors,
        "modes": {
            "scheme_agnostic": {
                "label": "Pure Lexical (Scheme-Agnostic)",
                "model": clf_agnostic,
                "feature_order": SCHEME_AGNOSTIC_FEATURES,
                "test_metrics": agnostic_metrics,
            },
            "strict_https": {
                "label": "Strict HTTPS Policy (With IsHTTPS)",
                "model": clf_strict,
                "feature_order": FEATURE_ORDER,
                "test_metrics": strict_metrics,
            },
        },
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    print(f"\nSaved updated bundle to: {MODEL_BUNDLE_PATH}", flush=True)


if __name__ == "__main__":
    main()
