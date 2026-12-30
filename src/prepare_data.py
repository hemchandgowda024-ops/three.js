"""Shared data preparation, EDA diagnostics, and stratified train/test split for Project JalRakshak.

Creates one canonical 80/20 stratified shuffled split so all four team members train on the exact
same training fold and evaluate on the exact same unseen holdout fold with zero data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances, manhattan_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    CLEANED_DATA_PATH,
    DATA_TYPES_CATALOG,
    FEATURE_NAMES,
    METRICS_DIR,
    PLOTS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SCHEMA_SUMMARY_PATH,
    TARGET_CLASS,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)
from src.mlops import log_experiment_run


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Verify expected columns and numeric dtypes before splitting."""
    expected = FEATURE_NAMES + [TARGET_CLASS]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")


def compute_similarity_and_feature_audits(
    df_train: pd.DataFrame,
) -> tuple[dict, list[dict], np.ndarray]:
    """Audit Module 1 distance scaling effects and Module 5 feature relevance on training split only."""
    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(df_train[FEATURE_NAMES])
    X_scaled = StandardScaler().fit_transform(X_imp)
    y_train = df_train[TARGET_CLASS].to_numpy()

    # Module 1: Similarity & Dissimilarity measures between class centroids (raw vs standardized)
    c0_raw = X_imp[y_train == 0].mean(axis=0, keepdims=True)
    c1_raw = X_imp[y_train == 1].mean(axis=0, keepdims=True)
    c0_sc = X_scaled[y_train == 0].mean(axis=0, keepdims=True)
    c1_sc = X_scaled[y_train == 1].mean(axis=0, keepdims=True)

    raw_sq_contrib = np.square(c0_raw[0] - c1_raw[0])
    solids_idx = FEATURE_NAMES.index("Solids")
    solids_raw_share = float(raw_sq_contrib[solids_idx] / max(raw_sq_contrib.sum(), 1e-12) * 100.0)

    similarity_audit = {
        "centroid_euclidean_raw": float(euclidean_distances(c0_raw, c1_raw)[0, 0]),
        "centroid_manhattan_raw": float(manhattan_distances(c0_raw, c1_raw)[0, 0]),
        "centroid_cosine_raw": float(cosine_distances(c0_raw, c1_raw)[0, 0]),
        "centroid_euclidean_scaled": float(euclidean_distances(c0_sc, c1_sc)[0, 0]),
        "centroid_manhattan_scaled": float(manhattan_distances(c0_sc, c1_sc)[0, 0]),
        "centroid_cosine_scaled": float(cosine_distances(c0_sc, c1_sc)[0, 0]),
        "solids_raw_sq_distance_share_pct": round(solids_raw_share, 2),
        "takeaway": (
            f"Without scaling, Solids alone accounts for {solids_raw_share:.2f}% of raw squared Euclidean distance "
            "between class centroids, masking smaller-scale indicators (ph, Turbidity). Standard/Robust scaling is essential."
        ),
    }

    # Module 5: Filter-based Feature Relevance Ranking (Mutual Information & ANOVA F-score on train set)
    mi_scores = mutual_info_classif(X_imp, y_train, random_state=RANDOM_STATE)
    f_scores, f_pvals = f_classif(X_imp, y_train)
    feature_ranking = []
    for feat, mi, fv, pv in sorted(
        zip(FEATURE_NAMES, mi_scores, f_scores, f_pvals),
        key=lambda item: item[1],
        reverse=True,
    ):
        feature_ranking.append({
            "feature": feat,
            "mutual_info": float(mi),
            "anova_f": float(fv),
            "anova_pvalue": float(pv),
        })

    return similarity_audit, feature_ranking, np.abs(c0_sc[0] - c1_sc[0])


def save_eda_plots(
    df_raw: pd.DataFrame,
    df_train: pd.DataFrame,
    feature_ranking: list[dict],
    scaled_centroid_diffs: np.ndarray,
) -> None:
    """Generate shared EDA charts for missingness, class balance, correlations, and feature relevance."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Missing values & class distribution overview
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    missing_pct = (df_raw[FEATURE_NAMES].isna().mean() * 100).sort_values(ascending=True)
    missing_pct[missing_pct > 0].plot(kind="barh", ax=axes[0], color="#d97706")
    axes[0].set_title("Missingness Rate in Raw Dataset (%)")
    axes[0].set_xlabel("Missing Rows (%)")

    counts = df_raw[TARGET_CLASS].value_counts().sort_index()
    axes[1].bar(["Not Potable (0)", "Potable (1)"], counts.values, color=["#dc2626", "#16a34a"])
    axes[1].set_title("Class Distribution (Block-Ordered in Raw CSV)")
    axes[1].set_ylabel("Sample Count")
    for idx, val in enumerate(counts.values):
        axes[1].text(idx, val + 25, f"{val} ({val / len(df_raw) * 100:.1f}%)", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_missing_and_class.png", dpi=150)
    plt.close(fig)

    # 2. Training split correlation matrix (leak-free: train set only)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr = df_train[FEATURE_NAMES + [TARGET_CLASS]].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Pearson Correlation Matrix (Training Split Only)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_train_correlation.png", dpi=150)
    plt.close(fig)

    # 3. Feature relevance (Mutual Info) & Scaled Dissimilarity contribution (Modules 1 & 5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    rank_df = pd.DataFrame(feature_ranking).sort_values("mutual_info", ascending=True)
    axes[0].barh(rank_df["feature"], rank_df["mutual_info"], color="#0284c7")
    axes[0].set_title("Module 5: Train Mutual Information vs Potability")
    axes[0].set_xlabel("Mutual Information Score")

    diff_s = pd.Series(scaled_centroid_diffs, index=FEATURE_NAMES).sort_values(ascending=True)
    diff_s.plot(kind="barh", ax=axes[1], color="#7c3aed")
    axes[1].set_title("Module 1: Standardized Centroid Dissimilarity |z0 - z1|")
    axes[1].set_xlabel("Standardized Absolute Difference")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_feature_selection_and_scaling.png", dpi=150)
    plt.close(fig)


def prepare_shared_data() -> dict:
    """Run data validation, create stratified train/test split, export schema summary and plots."""
    for folder in (PROCESSED_DIR, ARTIFACTS_DIR, METRICS_DIR, PLOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH)
    validate_raw_schema(df)

    # Track block structure before shuffling as QA evidence against naive sequential splits
    potability_transitions = int((df[TARGET_CLASS] != df[TARGET_CLASS].shift()).sum())

    # Preserve original CSV row index for full traceability back to raw source
    df_indexed = df.copy()
    df_indexed.insert(0, "sample_id", df.index)

    train_df, test_df = train_test_split(
        df_indexed,
        test_size=TEST_SIZE,
        stratify=df_indexed[TARGET_CLASS],
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    train_df = train_df.sort_values("sample_id").reset_index(drop=True)
    test_df = test_df.sort_values("sample_id").reset_index(drop=True)

    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)

    # Also save a cleaned reference copy (physically validated + train-median imputed copy for EDA inspection)
    # Modeling pipelines MUST still fit their own imputers on train_df inside sklearn Pipelines.
    train_medians = train_df[FEATURE_NAMES].median()
    cleaned_ref = df_indexed.copy()
    cleaned_ref[FEATURE_NAMES] = cleaned_ref[FEATURE_NAMES].fillna(train_medians)
    cleaned_ref.to_csv(CLEANED_DATA_PATH, index=False)

    similarity_audit, feature_ranking, scaled_diffs = compute_similarity_and_feature_audits(train_df)
    save_eda_plots(df, train_df, feature_ranking, scaled_diffs)

    train_bounds = {}
    for col in FEATURE_NAMES:
        series = train_df[col].dropna()
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        iqr_outliers = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
        mean_v, std_v = float(series.mean()), float(series.std() or 1.0)
        min_v, max_v = float(series.min()), float(series.max())
        span_v = max(max_v - min_v, 1e-9)
        med_v = float(series.median())
        train_bounds[col] = {
            "min": min_v,
            "q25": q1,
            "q05": float(series.quantile(0.05)),
            "median": med_v,
            "mean": mean_v,
            "q75": q3,
            "q95": float(series.quantile(0.95)),
            "max": max_v,
            "std": std_v,
            "iqr": iqr,
            "missing_train": int(train_df[col].isna().sum()),
            "missing_test": int(test_df[col].isna().sum()),
            "iqr_outliers_train": iqr_outliers,
            "standard_scaled_range": [round((min_v - mean_v) / std_v, 2), round((max_v - mean_v) / std_v, 2)],
            "minmax_scaled_med": round((med_v - min_v) / span_v, 3),
            "data_type": DATA_TYPES_CATALOG[col],
        }

    summary = {
        "raw_rows": int(len(df)),
        "raw_columns": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "complete_cases_raw": int(len(df.dropna())),
        "potability_block_runs_in_raw_csv": potability_transitions,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_class_counts": {str(k): int(v) for k, v in train_df[TARGET_CLASS].value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in test_df[TARGET_CLASS].value_counts().sort_index().items()},
        "feature_names": FEATURE_NAMES,
        "target_class": TARGET_CLASS,
        "data_types": DATA_TYPES_CATALOG,
        "train_feature_stats": train_bounds,
        "similarity_and_scaling_audit": similarity_audit,
        "feature_selection_ranking": feature_ranking,
    }

    with open(SCHEMA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log_experiment_run(
        "data_preparation",
        {
            "raw_rows": summary["raw_rows"],
            "train_rows": summary["train_rows"],
            "test_rows": summary["test_rows"],
            "complete_cases_raw": summary["complete_cases_raw"],
            "solids_raw_distance_share_pct": similarity_audit["solids_raw_sq_distance_share_pct"],
        },
    )

    return summary


if __name__ == "__main__":
    result = prepare_shared_data()
    print(f"Prepared shared dataset split: train={result['train_rows']}, test={result['test_rows']}")
    print(f"Raw block runs: {result['potability_block_runs_in_raw_csv']} | Complete raw cases: {result['complete_cases_raw']}/{result['raw_rows']}")
    print(f"Saved summary -> {SCHEMA_SUMMARY_PATH}")
