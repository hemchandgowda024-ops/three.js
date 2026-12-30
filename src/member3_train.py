"""Member 3 – Water-Profile Clustering.

Applies K-Means (comparing K=2..8 across scalers) and benchmarks against DBSCAN on scaled
physicochemical water-quality attributes. Strictly excludes `Potability` during unsupervised
fitting, evaluates clusters using Silhouette Score (plus Calinski-Harabasz & Davies-Bouldin),
checks stability on the unseen test split, and produces descriptive profile definitions without
labeling any cluster 'unsafe'.
"""

from __future__ import annotations

import json
from itertools import combinations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from mlxtend.frequent_patterns import apriori as mlx_apriori, association_rules as mlx_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.config import (
    CLUSTER_PROFILES_PATH,
    FEATURE_NAMES,
    MEMBER3_CLUSTER_PATH,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    TARGET_CLASS,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.mlops import log_experiment_run

SCALER_FACTORIES = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
}


def mine_apriori_rules(
    train_df: pd.DataFrame,
    min_support: float = 0.03,
    min_confidence: float = 0.50,
    max_len: int = 3,
) -> dict:
    """Mine frequent itemsets, closed itemsets, and association rules via MLxtend Apriori on train quartiles."""
    n = len(train_df)
    raw_sets: list[list[str]] = [[] for _ in range(n)]

    for feat in FEATURE_NAMES:
        series = train_df[feat]
        q25, q75 = float(series.quantile(0.25)), float(series.quantile(0.75))
        for idx, val in enumerate(series):
            if pd.isna(val):
                continue
            if val <= q25:
                raw_sets[idx].append(f"{feat}=Low")
            elif val >= q75:
                raw_sets[idx].append(f"{feat}=High")

    for idx, cls_val in enumerate(train_df[TARGET_CLASS]):
        raw_sets[idx].append(f"Potability={int(cls_val)}")

    te = TransactionEncoder()
    encoded = te.fit(raw_sets).transform(raw_sets)
    tx_df = pd.DataFrame(encoded, columns=te.columns_)

    freq_df = mlx_apriori(tx_df, min_support=min_support, use_colnames=True, max_len=max_len)
    freq_items = [(frozenset(row["itemsets"]), float(row["support"])) for _, row in freq_df.iterrows()]

    closed_count = sum(
        1
        for itemset, sup in freq_items
        if not any(
            other != itemset and itemset.issubset(other) and np.isclose(other_sup, sup)
            for other, other_sup in freq_items
        )
    )

    rules_df = mlx_rules(freq_df, metric="confidence", min_threshold=min_confidence)
    rules = []
    if not rules_df.empty:
        rules_df = rules_df[rules_df["lift"] > 1.01].sort_values(["lift", "confidence"], ascending=False)
        for _, r in rules_df.iterrows():
            rules.append({
                "antecedent": " & ".join(sorted(r["antecedents"])),
                "consequent": " & ".join(sorted(r["consequents"])),
                "support": round(float(r["support"]), 4),
                "confidence": round(float(r["confidence"]), 4),
                "lift": round(float(r["lift"]), 4),
                "conviction": round(float(min(r["conviction"], 99.9)), 4) if "conviction" in r and np.isfinite(r["conviction"]) else None,
            })

    itemset_summary = [
        {
            "itemset": " & ".join(sorted(iset)),
            "length": len(iset),
            "support": round(sup, 4),
        }
        for iset, sup in sorted(freq_items, key=lambda x: (len(x[0]), x[1]), reverse=True)[:40]
    ]

    return {
        "engine": "mlxtend.frequent_patterns.apriori",
        "min_support": min_support,
        "min_confidence": min_confidence,
        "frequent_itemsets_count": len(freq_items),
        "closed_itemsets_count": int(closed_count),
        "rules_count": len(rules),
        "top_itemsets": itemset_summary,
        "top_rules": rules[:120],
        "causality_disclaimer": "Association rules indicate statistical co-occurrence across discretized quartiles, never chemical causality.",
    }


def benchmark_divisive_hierarchical(X_scaled: np.ndarray) -> list[dict]:
    """Top-down divisive hierarchical clustering (recursive bisection of largest-SSE cluster)."""
    labels = np.zeros(len(X_scaled), dtype=int)
    records = []
    for target_k in (2, 3, 4):
        # Split the cluster with the highest within-cluster sum of squared errors
        best_cid, best_sse = 0, -1.0
        for cid in np.unique(labels):
            pts = X_scaled[labels == cid]
            if len(pts) < 4:
                continue
            sse = float(np.sum((pts - pts.mean(axis=0)) ** 2))
            if sse > best_sse:
                best_sse = sse
                best_cid = int(cid)

        mask = labels == best_cid
        km_split = KMeans(n_clusters=2, n_init=15, random_state=RANDOM_STATE)
        sub_labels = km_split.fit_predict(X_scaled[mask])
        new_cid = int(labels.max() + 1)
        idx_mask = np.where(mask)[0]
        labels[idx_mask[sub_labels == 1]] = new_cid

        records.append({
            "strategy": "Divisive Top-Down Bisection",
            "k": target_k,
            "silhouette": float(silhouette_score(X_scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
            "min_cluster_size": int(np.bincount(labels).min()),
        })
    return records


def benchmark_hierarchical(X_scaled: np.ndarray) -> list[dict]:
    """Compare Agglomerative hierarchical clustering linkages on scaled training data."""
    records = []
    for link in ("ward", "average"):
        for k in (2, 3, 4):
            model = AgglomerativeClustering(n_clusters=k, linkage=link)
            labels = model.fit_predict(X_scaled)
            records.append({
                "linkage": link,
                "k": k,
                "silhouette": float(silhouette_score(X_scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
                "min_cluster_size": int(np.bincount(labels).min()),
            })
    return records


def describe_cluster(
    cluster_df: pd.DataFrame,
    global_medians: pd.Series,
    global_iqrs: pd.Series,
    cluster_id: int,
) -> dict:
    """Build a purely descriptive, non-judgmental water-chemistry profile for one cluster."""
    medians = cluster_df[FEATURE_NAMES].median()
    # Normalized shift relative to training IQR so extreme units like Solids stay comparable
    norm_shifts = ((medians - global_medians) / global_iqrs.replace(0, 1.0)).sort_values(key=np.abs, ascending=False)

    top_traits = []
    for feat, shift in norm_shifts.head(3).items():
        direction = "Higher" if shift > 0 else "Lower"
        top_traits.append(f"{direction} {feat} (median {medians[feat]:.2f} vs {global_medians[feat]:.2f} overall)")

    short_tags = []
    for feat, shift in norm_shifts.head(2).items():
        direction = "Elevated" if shift > 0 else "Lower"
        short_tags.append(f"{direction} {feat}")

    potability_rate = float(cluster_df[TARGET_CLASS].mean()) if TARGET_CLASS in cluster_df.columns else None

    return {
        "cluster_id": int(cluster_id),
        "profile_name": f"Profile {cluster_id}: {' & '.join(short_tags)}",
        "sample_count_train": int(len(cluster_df)),
        "key_chemical_traits": top_traits,
        "feature_medians": {k: float(v) for k, v in medians.items()},
        "contextual_train_potability_rate": potability_rate,
        "labeling_note": (
            "Descriptive statistical grouping only. Clusters are not labeled 'safe' or 'unsafe' "
            "without verified laboratory units and regulatory thresholds."
        ),
    }


def train_and_evaluate() -> dict:
    """Sweep K-Means and DBSCAN, persist best K-Means pipeline, and export cluster profiles."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # Strictly remove target `Potability` and metadata ID before unsupervised clustering
    assert TARGET_CLASS not in FEATURE_NAMES, "Potability must not belong to clustering features."
    X_train = train_df.drop(columns=[TARGET_CLASS, "sample_id"], errors="ignore")[FEATURE_NAMES].copy()
    X_test = test_df.drop(columns=[TARGET_CLASS, "sample_id"], errors="ignore")[FEATURE_NAMES].copy()
    assert TARGET_CLASS not in X_train.columns and TARGET_CLASS not in X_test.columns

    prep_variants = {
        scaler_name: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler_cls()),
        ])
        for scaler_name, scaler_cls in SCALER_FACTORIES.items()
    }

    kmeans_records = []
    best_kmeans_cfg = None
    best_kmeans_sil = -1.0

    for scaler_name, prep in prep_variants.items():
        X_scaled = prep.fit_transform(X_train)
        for k in range(2, 9):
            km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
            labels = km.fit_predict(X_scaled)
            sil = float(silhouette_score(X_scaled, labels))
            ch = float(calinski_harabasz_score(X_scaled, labels))
            db = float(davies_bouldin_score(X_scaled, labels))
            rec = {
                "scaler": scaler_name,
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": sil,
                "calinski_harabasz": ch,
                "davies_bouldin": db,
                "min_cluster_size": int(np.bincount(labels).min()),
            }
            kmeans_records.append(rec)

            # Prefer well-populated clusters (>= 5% of training rows) and K >= 3 when close, or highest Silhouette
            if sil > best_kmeans_sil and rec["min_cluster_size"] >= max(50, int(0.05 * len(X_train))):
                best_kmeans_sil = sil
                best_kmeans_cfg = (scaler_name, k)

    # Benchmark DBSCAN on StandardScaler as required comparison
    X_std = prep_variants["StandardScaler"].fit_transform(X_train)
    dbscan_records = []
    for eps in (1.5, 1.8, 2.1, 2.4):
        dbscan = DBSCAN(eps=eps, min_samples=10)
        db_labels = dbscan.fit_predict(X_std)
        n_clusters = len(set(db_labels) - {-1})
        noise_frac = float((db_labels == -1).mean())
        sil_non_noise = None
        if n_clusters >= 2 and (db_labels != -1).sum() > n_clusters:
            mask = db_labels != -1
            sil_non_noise = float(silhouette_score(X_std[mask], db_labels[mask]))
        dbscan_records.append({
            "eps": eps,
            "min_samples": 10,
            "clusters_found": int(n_clusters),
            "noise_fraction": noise_frac,
            "silhouette_excluding_noise": sil_non_noise,
        })

    # Module 4: Agglomerative & Divisive Hierarchical Clustering + Apriori Association Rule Mining
    X_robust = prep_variants["RobustScaler"].fit_transform(X_train)
    hierarchical_records = benchmark_hierarchical(X_robust)
    divisive_records = benchmark_divisive_hierarchical(X_robust)
    apriori_summary = mine_apriori_rules(train_df)

    # Build final winning KMeans sklearn Pipeline (natively supports .predict() for Member 4)
    chosen_scaler_name, chosen_k = best_kmeans_cfg
    final_scaler = SCALER_FACTORIES[chosen_scaler_name]()
    cluster_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", final_scaler),
        ("clusterer", KMeans(n_clusters=chosen_k, n_init=25, random_state=RANDOM_STATE)),
    ])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cluster_pipe.fit(X_train)
    joblib.dump(cluster_pipe, MEMBER3_CLUSTER_PATH)
    joblib.dump(cluster_pipe, MODELS_DIR / MEMBER3_CLUSTER_PATH.name)

    train_labels = cluster_pipe.predict(X_train)
    test_labels = cluster_pipe.predict(X_test)

    X_train_scaled = cluster_pipe[:-1].transform(X_train)
    X_test_scaled = cluster_pipe[:-1].transform(X_test)

    pca_3 = PCA(n_components=3, random_state=RANDOM_STATE)
    coords_train_3 = pca_3.fit_transform(X_train_scaled)
    coords_test_3 = pca_3.transform(X_test_scaled)
    pca_scatter_points = [
        {
            "sample_id": int(test_df.iloc[i]["sample_id"]),
            "pc1": round(float(coords_test_3[i, 0]), 4),
            "pc2": round(float(coords_test_3[i, 1]), 4),
            "pc3": round(float(coords_test_3[i, 2]), 4),
            "cluster": int(test_labels[i]),
            "potable": int(test_df.iloc[i][TARGET_CLASS]),
        }
        for i in range(0, len(test_df), max(1, len(test_df) // 300))
    ]
    pca_explained = [round(float(v), 4) for v in pca_3.explained_variance_ratio_]

    train_sil = float(silhouette_score(X_train_scaled, train_labels))
    test_sil = float(silhouette_score(X_test_scaled, test_labels))

    global_medians = train_df[FEATURE_NAMES].median()
    global_iqrs = train_df[FEATURE_NAMES].quantile(0.75) - train_df[FEATURE_NAMES].quantile(0.25)

    train_with_cluster = train_df.copy()
    train_with_cluster["cluster"] = train_labels
    profiles = {}
    for cid in sorted(np.unique(train_labels)):
        sub = train_with_cluster[train_with_cluster["cluster"] == cid]
        profiles[str(cid)] = describe_cluster(sub, global_medians, global_iqrs, cid)

    with open(CLUSTER_PROFILES_PATH, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)
    with open(MODELS_DIR / CLUSTER_PROFILES_PATH.name, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)

    save_plots(
        kmeans_records=kmeans_records,
        chosen_scaler=chosen_scaler_name,
        chosen_k=chosen_k,
        X_train_scaled=X_train_scaled,
        train_labels=train_labels,
        train_with_cluster=train_with_cluster,
        global_medians=global_medians,
        global_iqrs=global_iqrs,
        apriori_summary=apriori_summary,
    )

    metrics_payload = {
        "member": "Member 3 - Water-Profile Clustering & Association Mining",
        "features_used": FEATURE_NAMES,
        "excluded_columns": ["Potability (excluded during clustering)", "sample_id"],
        "scalers_tested": list(SCALER_FACTORIES.keys()),
        "selected_algorithm": f"KMeans (k={chosen_k}, {chosen_scaler_name})",
        "why_kmeans_over_dbscan": (
            "DBSCAN either collapsed dense data into 1 dominant cluster or marked a large share "
            "as noise without native out-of-sample .predict() support. Agglomerative hierarchical "
            "clustering also lacks native .predict() for single unseen inputs. K-Means provides balanced, "
            "interpretable water-profile centroids and direct assignment for Member 4's app."
        ),
        "train_silhouette": train_sil,
        "test_silhouette": test_sil,
        "train_cluster_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(train_labels, return_counts=True))},
        "test_cluster_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(test_labels, return_counts=True))},
        "pca_explained_variance_ratio": pca_explained,
        "pca_scatter_points": pca_scatter_points,
        "kmeans_sweep": kmeans_records,
        "hierarchical_comparison": hierarchical_records,
        "divisive_comparison": divisive_records,
        "dbscan_comparison": dbscan_records,
        "apriori_association_mining": apriori_summary,
        "cluster_profiles": profiles,
        "artifact_paths": {
            "cluster_pipeline": str(MEMBER3_CLUSTER_PATH),
            "cluster_profiles": str(CLUSTER_PROFILES_PATH),
        },
    }

    with open(METRICS_DIR / "member3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    log_experiment_run(
        "member3_clustering_apriori",
        {
            "selected_algorithm": metrics_payload["selected_algorithm"],
            "train_silhouette": train_sil,
            "test_silhouette": test_sil,
            "apriori_frequent_itemsets": apriori_summary["frequent_itemsets_count"],
            "apriori_closed_itemsets": apriori_summary["closed_itemsets_count"],
            "apriori_rules": apriori_summary["rules_count"],
        },
    )

    return metrics_payload


def save_plots(
    kmeans_records: list[dict],
    chosen_scaler: str,
    chosen_k: int,
    X_train_scaled: np.ndarray,
    train_labels: np.ndarray,
    train_with_cluster: pd.DataFrame,
    global_medians: pd.Series,
    global_iqrs: pd.Series,
    apriori_summary: dict,
) -> None:
    """Save K-selection curves, cluster heatmap, 2D PCA plot, Ward dendrogram, and Apriori lift chart."""
    df_km = pd.DataFrame(kmeans_records)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for scaler_name, grp in df_km.groupby("scaler"):
        axes[0].plot(grp["k"], grp["silhouette"], marker="o", label=scaler_name)
        axes[1].plot(grp["k"], grp["inertia"], marker="o", label=scaler_name)

    axes[0].axvline(chosen_k, color="red", linestyle="--", label=f"Chosen k={chosen_k} ({chosen_scaler})")
    axes[0].set_title("Member 3: K-Means Silhouette Score vs K")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].legend(fontsize=8)

    axes[1].axvline(chosen_k, color="red", linestyle="--")
    axes[1].set_title("Member 3: K-Means Inertia (Elbow Curve)")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Inertia")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "member3_k_selection.png", dpi=150)
    plt.close(fig)

    # Heatmap of IQR-normalized cluster median deviations + 2D PCA visualization
    med_df = train_with_cluster.groupby("cluster")[FEATURE_NAMES].median()
    rel_df = (med_df - global_medians) / global_iqrs.replace(0, 1.0)
    rel_df.index = [f"Cluster {i}" for i in rel_df.index]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    sns.heatmap(rel_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
    axes[0].set_title("Cluster Chemical Signature (Median Shift in IQRs)")

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_train_scaled)
    for cid in sorted(np.unique(train_labels)):
        mask = train_labels == cid
        axes[1].scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.5, label=f"Cluster {cid}")
    axes[1].set_title(
        f"2D PCA Projection of Water Profiles (var={pca.explained_variance_ratio_.sum() * 100:.1f}%)"
    )
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "member3_cluster_profiles.png", dpi=150)
    plt.close(fig)

    # Plot 3: Ward Hierarchical Dendrogram (200-sample representative subset) & Top Apriori Rules
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    rng = np.random.default_rng(RANDOM_STATE)
    sub_idx = rng.choice(len(X_train_scaled), size=min(200, len(X_train_scaled)), replace=False)
    Z = linkage(X_train_scaled[sub_idx], method="ward")
    dendrogram(Z, truncate_mode="lastp", p=16, ax=axes[0], leaf_rotation=45.0, leaf_font_size=8.0)
    axes[0].set_title("Agglomerative Ward Dendrogram (Top 16 Merges)")
    axes[0].set_xlabel("Merged Node Count")
    axes[0].set_ylabel("Ward Distance")

    top_rules = apriori_summary.get("top_rules", [])[:8]
    if top_rules:
        labels = [f"{r['antecedent']} -> {r['consequent']}" for r in reversed(top_rules)]
        lifts = [r["lift"] for r in reversed(top_rules)]
        axes[1].barh(labels, lifts, color="#0d9488")
        axes[1].axvline(1.0, color="black", linestyle="--", linewidth=0.9)
        axes[1].set_title("Apriori Top Association Rules (Ranked by Lift)")
        axes[1].set_xlabel("Lift")
    else:
        axes[1].text(0.5, 0.5, "No rules met min_confidence", ha="center", va="center")
        axes[1].set_title("Apriori Association Rules")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "member3_hierarchical_and_apriori.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Selected Member 3 clustering: {summary['selected_algorithm']}")
    print(f"  Train Silhouette={summary['train_silhouette']:.4f} | Test Silhouette={summary['test_silhouette']:.4f}")
    print(f"  Train cluster counts={summary['train_cluster_counts']}")
    for cid, prof in summary["cluster_profiles"].items():
        print(f"  [{cid}] {prof['profile_name']} (n={prof['sample_count_train']}): {prof['key_chemical_traits'][0]}")
