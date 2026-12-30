# %% [markdown]
# # Member 3 — Water-Profile Clustering & Apriori Mining
# **Project JalRakshak | BCIML503 Module 4 (k-Means, Hierarchical, DBSCAN & Apriori Association Rules)**
#
# - Excludes `Potability` cleanly during all unsupervised clustering fits.
# - Benchmarks `KMeans` (`K=2..8`), `AgglomerativeClustering` (Ward/Average + Dendrogram), and `DBSCAN`.
# - Describes groups using parameter patterns without labeling any cluster `'unsafe'`.
# - Mines frequent & closed itemsets plus association rules using pure-Python **Apriori**.

# %%
import json
import os
from itertools import combinations
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

SCALER_FACTORIES = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
}

RANDOM_STATE = 42
FEATURE_NAMES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

DATA_PATH = (
    Path("data/raw/water_potability.csv")
    if Path("data/raw/water_potability.csv").exists()
    else Path("water_potability.csv")
)
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ### Step 1 — Load Data & Split (Cluster Only on the 9 Scaled Chemical Features)

# %%
df = pd.read_csv(DATA_PATH)
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["Potability"],
    shuffle=True,
    random_state=RANDOM_STATE,
)
# Explicitly remove Potability before clustering to prevent target leakage
X_train = train_df.drop(columns=["Potability", "sample_id"], errors="ignore")[FEATURE_NAMES].copy()
X_test = test_df.drop(columns=["Potability", "sample_id"], errors="ignore")[FEATURE_NAMES].copy()
assert "Potability" not in X_train.columns and "Potability" not in X_test.columns

scaled_train = {
    sc_name: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", sc_cls())]).fit_transform(X_train)
    for sc_name, sc_cls in SCALER_FACTORIES.items()
}
X_std = scaled_train["StandardScaler"]
X_rob = scaled_train["RobustScaler"]

# %% [markdown]
# ### Step 2 — Compare K-Means, Agglomerative Hierarchical & DBSCAN

# %%
km_rows = []
best_sil, best_cfg = -1.0, ("RobustScaler", 2)
for sc_name, X_sc in scaled_train.items():
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_sc)
        sil = float(silhouette_score(X_sc, labels))
        min_sz = int(np.bincount(labels).min())
        km_rows.append({"scaler": sc_name, "k": k, "silhouette": round(sil, 4), "inertia": round(float(km.inertia_), 1), "min_size": min_sz})
        if sil > best_sil and min_sz >= int(0.05 * len(X_sc)):
            best_sil, best_cfg = sil, (sc_name, k)

print("Scalers tested (excluding Potability):", list(SCALER_FACTORIES.keys()))
print("K-Means Sweep:")
print(pd.DataFrame(km_rows).to_string(index=False))

hier_rows = []
for link in ("ward", "average"):
    for k in (2, 3, 4):
        lbl = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X_rob)
        hier_rows.append({
            "linkage": link,
            "k": k,
            "silhouette": round(float(silhouette_score(X_rob, lbl)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_rob, lbl)), 2),
            "min_size": int(np.bincount(lbl).min()),
        })
print("\nHierarchical Agglomerative Comparison:")
print(pd.DataFrame(hier_rows).to_string(index=False))

db_rows = []
for eps in (1.5, 1.8, 2.1, 2.4):
    lbl = DBSCAN(eps=eps, min_samples=10).fit_predict(X_std)
    db_rows.append({"eps": eps, "clusters": len(set(lbl) - {-1}), "noise_pct": round(float((lbl == -1).mean() * 100), 1)})
print("\nDBSCAN Comparison:")
print(pd.DataFrame(db_rows).to_string(index=False))

# %% [markdown]
# ### Step 3 — Fit Best K-Means Pipeline & Build Non-Judgmental Chemical Profiles

# %%
chosen_scaler_name, chosen_k = best_cfg
scaler_obj = SCALER_FACTORIES[chosen_scaler_name]()
cluster_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", scaler_obj),
    ("clusterer", KMeans(n_clusters=chosen_k, n_init=25, random_state=RANDOM_STATE)),
])
cluster_pipe.fit(X_train)

train_lbl = cluster_pipe.predict(X_train)
test_lbl = cluster_pipe.predict(X_test)
print(
    f"\nChosen Model: KMeans(k={chosen_k}, {chosen_scaler_name}) | "
    f"Train Sil={silhouette_score(cluster_pipe[:-1].transform(X_train), train_lbl):.4f} | "
    f"Test Sil={silhouette_score(cluster_pipe[:-1].transform(X_test), test_lbl):.4f}"
)

global_med = X_train.median()
global_iqr = (X_train.quantile(0.75) - X_train.quantile(0.25)).replace(0, 1.0)
train_clustered = train_df.copy()
train_clustered["cluster"] = train_lbl

profiles = {}
for cid in sorted(np.unique(train_lbl)):
    sub = train_clustered[train_clustered["cluster"] == cid]
    med = sub[FEATURE_NAMES].median()
    shifts = ((med - global_med) / global_iqr).sort_values(key=np.abs, ascending=False)
    traits = [f"{'Higher' if s > 0 else 'Lower'} {f} (median {med[f]:.2f} vs {global_med[f]:.2f})" for f, s in shifts.head(3).items()]
    tags = [f"{'Elevated' if s > 0 else 'Lower'} {f}" for f, s in shifts.head(2).items()]
    profiles[str(cid)] = {
        "cluster_id": int(cid),
        "profile_name": f"Profile {cid}: {' & '.join(tags)}",
        "sample_count_train": int(len(sub)),
        "key_chemical_traits": traits,
        "contextual_train_potability_rate": float(sub["Potability"].mean()),
        "labeling_note": "Descriptive statistical grouping only. Clusters are not labeled 'safe' or 'unsafe' without verified laboratory units and regulatory thresholds.",
    }
    print(f"Cluster {cid}: {profiles[str(cid)]['profile_name']} (n={len(sub)}) -> {traits[0]}")

# %% [markdown]
# ### Step 4 — Module 4: Apriori Frequent Itemsets, Closed Itemsets & Association Rules

# %%
n = len(train_df)
tx_sets = [set() for _ in range(n)]
for feat in FEATURE_NAMES:
    q25, q75 = float(train_df[feat].quantile(0.25)), float(train_df[feat].quantile(0.75))
    for i, v in enumerate(train_df[feat]):
        if not pd.isna(v):
            if v <= q25:
                tx_sets[i].add(f"{feat}=Low")
            elif v >= q75:
                tx_sets[i].add(f"{feat}=High")
for i, yv in enumerate(train_df["Potability"]):
    tx_sets[i].add(f"Potability={int(yv)}")
transactions = [frozenset(s) for s in tx_sets]

min_support, min_confidence = 0.04, 0.55
counts = {}
for t in transactions:
    for it in t:
        counts[it] = counts.get(it, 0) + 1
freq = {frozenset([k]): c / n for k, c in counts.items() if c >= min_support * n}
prev = list(freq.keys())
k = 2
while prev and k <= 3:
    prev_set = set(prev)
    cands = {
        prev[i] | prev[j]
        for i in range(len(prev))
        for j in range(i + 1, len(prev))
        if len(prev[i] | prev[j]) == k and all((prev[i] | prev[j]) - frozenset([x]) in prev_set for x in (prev[i] | prev[j]))
    }
    nxt = []
    for c in cands:
        cnt = sum(1 for t in transactions if c.issubset(t))
        if cnt >= min_support * n:
            freq[c] = cnt / n
            nxt.append(c)
    prev = nxt
    k += 1

rules = []
for itemset, sup in freq.items():
    if len(itemset) >= 2:
        for ant_sz in range(1, len(itemset)):
            for ant_t in combinations(sorted(itemset), ant_sz):
                ant = frozenset(ant_t)
                cons = itemset - ant
                conf = sup / freq[ant]
                lift = conf / freq[cons]
                if conf >= min_confidence and lift > 1.02:
                    rules.append({"antecedent": " & ".join(sorted(ant)), "consequent": " & ".join(sorted(cons)), "support": round(sup, 4), "confidence": round(conf, 4), "lift": round(lift, 4)})

rules_df = pd.DataFrame(rules).sort_values(["lift", "confidence"], ascending=False)
print(f"\nApriori Frequent Itemsets: {len(freq)} | Confident Rules: {len(rules_df)}")
print(rules_df.head(8).to_string(index=False))

# %% [markdown]
# ### Step 5 — Visualize Clusters, Ward Dendrogram & Apriori Rules

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
rel_df = (train_clustered.groupby("cluster")[FEATURE_NAMES].median() - global_med) / global_iqr
sns.heatmap(rel_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Cluster Chemical Signature (IQR Shift)")

Z = linkage(X_rob[:200], method="ward")
dendrogram(Z, truncate_mode="lastp", p=16, ax=axes[1], leaf_rotation=45.0, leaf_font_size=8.0)
axes[1].set_title("Ward Hierarchical Dendrogram (Top 16 Merges)")

top_r = rules_df.head(6).iloc[::-1]
axes[2].barh([f"{r.antecedent} -> {r.consequent}" for r in top_r.itertuples()], top_r["lift"], color="#0d9488")
axes[2].axvline(1.0, color="black", linestyle="--")
axes[2].set_title("Top Apriori Rules (Lift)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Step 6 — Save Clustering Artifact & Cluster Profiles

# %%
joblib.dump(cluster_pipe, ARTIFACTS_DIR / "member3_clusterer.joblib")
with open(ARTIFACTS_DIR / "cluster_profiles.json", "w", encoding="utf-8") as f:
    json.dump(profiles, f, indent=2)
print("Saved -> artifacts/member3_clusterer.joblib & artifacts/cluster_profiles.json")
