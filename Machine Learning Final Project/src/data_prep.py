"""M1: Data Loading, Schema Audit, and Leakage-Free Group-Aware Splitting.

Owner: Joseph RAYAR (Module M1)
Dataset: PhiUSIIL Phishing URL (Website) Dataset (UCI ID: 967)
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_CSV_PATH = RAW_DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/"
    "phiusiil+phishing+url+dataset.zip"
)

IDENTIFIER_COLS = ["FILENAME", "URL", "Domain", "Title"]
CATEGORICAL_COLS = ["TLD"]
TARGET_COL = "label"

URL_ONLY_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "URLSimilarityIndex",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]


def download_phiusiil(dest_path: Path = RAW_CSV_PATH) -> Path:
    """Download the PhiUSIIL dataset from UCI if not already cached locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        return dest_path

    with urllib.request.urlopen(UCI_ZIP_URL, timeout=60) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise FileNotFoundError("No CSV file found inside UCI PhiUSIIL zip archive.")
        with zf.open(csv_members[0]) as src_f, open(dest_path, "wb") as out_f:
            out_f.write(src_f.read())

    return dest_path


def load_and_audit_raw_data(csv_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Load PhiUSIIL CSV, remap target (1=Phishing, 0=Legitimate), and validate schema."""
    if not csv_path.exists():
        download_phiusiil(csv_path)

    df = pd.read_csv(csv_path)

    # Raw UCI label: 1 = Legitimate, 0 = Phishing -> remap to 1 = Phishing, 0 = Legitimate
    if TARGET_COL not in df.columns:
        raise KeyError(f"Expected target column '{TARGET_COL}' not found.")

    df["target"] = (1 - df[TARGET_COL]).astype(int)
    df = df.drop(columns=[TARGET_COL])

    return df


def get_feature_sets(df: pd.DataFrame) -> Tuple[list[str], list[str], list[str]]:
    """Return (full_numeric_cols, categorical_cols, url_only_cols) verified against schema."""
    excluded = set(IDENTIFIER_COLS) | set(CATEGORICAL_COLS) | {"target"}
    full_numeric_cols = [c for c in df.columns if c not in excluded]
    categorical_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
    url_only_cols = [c for c in URL_ONLY_FEATURES if c in full_numeric_cols]

    missing_url_feats = set(URL_ONLY_FEATURES) - set(url_only_cols)
    if missing_url_feats:
        raise ValueError(f"Expected URL-only features missing from dataset: {missing_url_feats}")

    return full_numeric_cols, categorical_cols, url_only_cols


def make_group_aware_split(
    df: pd.DataFrame,
    group_col: str = "Domain",
    target_col: str = "target",
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create deterministic 70% Train / 15% Val / 15% Test indices grouped by Domain.

    Splits at the unique-domain level stratified by domain majority label so that
    multiple URLs sharing the exact same domain never leak across splits.
    """
    dom_stats = df.groupby(group_col, sort=True)[target_col].mean()
    domains = dom_stats.index.to_numpy()
    dom_labels = (dom_stats.to_numpy() >= 0.5).astype(int)

    train_doms, temp_doms, _, temp_labels = train_test_split(
        domains,
        dom_labels,
        test_size=0.30,
        stratify=dom_labels,
        random_state=random_state,
    )
    val_doms, test_doms = train_test_split(
        temp_doms,
        test_size=0.50,
        stratify=temp_labels,
        random_state=random_state,
    )

    train_set = set(train_doms)
    val_set = set(val_doms)
    test_set = set(test_doms)

    assert train_set.isdisjoint(val_set), "Domain leakage between train and val!"
    assert train_set.isdisjoint(test_set), "Domain leakage between train and test!"
    assert val_set.isdisjoint(test_set), "Domain leakage between val and test!"

    dom_series = df[group_col]
    train_idx = np.flatnonzero(dom_series.isin(train_set).to_numpy())
    val_idx = np.flatnonzero(dom_series.isin(val_set).to_numpy())
    test_idx = np.flatnonzero(dom_series.isin(test_set).to_numpy())

    return train_idx, val_idx, test_idx


def make_group_cv_folds(
    df_train: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "Domain",
    target_col: str = "target",
    random_state: int = RANDOM_STATE,
) -> list[Tuple[np.ndarray, np.ndarray]]:
    """Build fast deterministic group-aware Stratified K-Fold splits on df_train."""
    dom_stats = df_train.groupby(group_col, sort=True)[target_col].mean()
    domains = dom_stats.index.to_numpy()
    dom_labels = (dom_stats.to_numpy() >= 0.5).astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dom_to_fold: Dict[str, int] = {}
    for fold_id, (_, val_dom_pos) in enumerate(skf.split(domains, dom_labels)):
        for dom in domains[val_dom_pos]:
            dom_to_fold[dom] = fold_id

    row_folds = df_train[group_col].map(dom_to_fold).to_numpy()
    folds = []
    for fold_id in range(n_splits):
        val_mask = row_folds == fold_id
        folds.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))

    return folds


if __name__ == "__main__":
    df_raw = load_and_audit_raw_data()
    full_num_cols, cat_cols, url_cols = get_feature_sets(df_raw)
    tr_idx, va_idx, te_idx = make_group_aware_split(df_raw)

    print(f"Dataset shape: {df_raw.shape}")
    print(f"Missing values: {int(df_raw.isna().sum().sum())}")
    print(f"Target distribution (1=Phishing): {df_raw['target'].value_counts(normalize=True).to_dict()}")
    print(f"Unique domains: {df_raw['Domain'].nunique()}")
    print(f"Full numeric features: {len(full_num_cols)} | Categorical: {cat_cols} | URL-only: {len(url_cols)}")
    print(
        f"Split sizes -> Train: {len(tr_idx)} ({len(tr_idx)/len(df_raw):.2%}), "
        f"Val: {len(va_idx)} ({len(va_idx)/len(df_raw):.2%}), "
        f"Test: {len(te_idx)} ({len(te_idx)/len(df_raw):.2%})"
    )
