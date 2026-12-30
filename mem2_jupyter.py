# %% [markdown]
# # Member 2 — Potability Classification & Anomaly Detection
# **Project JalRakshak | BCIML503 Module 3 (Decision Tree, Bayes, k-NN, Bagging, Random Forests, Boosting)**
#
# - Benchmarks all 7 Module 3 classifiers on stratified 5-fold CV and tunes cutoff threshold without test leakage.
# - Trains an unsupervised `IsolationForest` detector (`Potability` excluded).
# - Explains **why classification and anomaly detection may disagree** and saves `.joblib` pipelines.

# %%
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    BaggingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
# ### Step 1 — Load Data & Stratified Split

# %%
df = pd.read_csv(DATA_PATH)
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["Potability"],
    shuffle=True,
    random_state=RANDOM_STATE,
)
X_train, y_train = train_df[FEATURE_NAMES], train_df["Potability"]
X_test, y_test = test_df[FEATURE_NAMES], test_df["Potability"]
print(f"Train={len(X_train)}, Test={len(X_test)} | Train Potable Rate={y_train.mean():.3f}")

# %% [markdown]
# ### Step 2 — Compare 7 BCIML503 Module 3 Classifiers (5-Fold Stratified CV)

# %%
candidates = {
    "LogisticRegression": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "DecisionTreePruned": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", DecisionTreeClassifier(criterion="gini", max_depth=8, ccp_alpha=0.002, class_weight="balanced", random_state=RANDOM_STATE)),
    ]),
    "GaussianNB": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("model", GaussianNB()),
    ]),
    "KNeighborsClassifier": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=11, weights="distance")),
    ]),
    "BaggingClassifier": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=RANDOM_STATE), n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
    "RandomForestClassifier": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestClassifier(n_estimators=350, max_depth=14, min_samples_leaf=2, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
    "HistGradientBoostingClassifier": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=200, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
roc_curves = {}
fitted = {}

for name, pipe in candidates.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring={"roc_auc": "roc_auc", "f1_macro": "f1_macro"})
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    probs = pipe.predict_proba(X_test)[:, 1]
    preds_05 = (probs >= 0.50).astype(int)
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_curves[name] = (fpr, tpr, roc_auc_score(y_test, probs))
    rows.append({
        "model": name,
        "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
        "cv_f1_macro": round(float(scores["test_f1_macro"].mean()), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "test_f1_macro_05": round(float(f1_score(y_test, preds_05, average="macro")), 4),
        "test_acc_05": round(float(accuracy_score(y_test, preds_05)), 4),
    })

comp_df = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
print(comp_df.to_string(index=False))

best_name = comp_df.iloc[0]["model"]
best_clf = fitted[best_name]

# %% [markdown]
# ### Step 3 — Out-of-Fold Probability Threshold Tuning & Unseen Evaluation

# %%
oof_probs = cross_val_predict(candidates[best_name], X_train, y_train, cv=cv, method="predict_proba")[:, 1]
best_thresh, best_oof_f1 = 0.50, -1.0
for th in np.arange(0.30, 0.66, 0.01):
    score = f1_score(y_train, (oof_probs >= th).astype(int), average="macro")
    if score > best_oof_f1:
        best_oof_f1, best_thresh = score, float(round(th, 2))

test_probs = best_clf.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= best_thresh).astype(int)
cm = confusion_matrix(y_test, test_preds)

print(f"\nSelected Classifier: {best_name} | OOF-Tuned Threshold: {best_thresh}")
print(classification_report(y_test, test_preds, target_names=["Not Potable (0)", "Potable (1)"]))

# %% [markdown]
# ### Step 4 — Unsupervised Isolation Forest & Disagreement Analysis

# %%
anomaly_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
    ("detector", IsolationForest(n_estimators=300, contamination=0.05, random_state=RANDOM_STATE, n_jobs=-1)),
])
anomaly_pipe.fit(X_train)

anom_flag = anomaly_pipe.predict(X_test)  # -1 = anomaly, 1 = normal
anom_score = anomaly_pipe.decision_function(X_test)
is_anom = anom_flag == -1
is_pot = test_preds == 1

breakdown = {
    "Potable + Normal": int((is_pot & ~is_anom).sum()),
    "Potable + Anomaly (Disagree)": int((is_pot & is_anom).sum()),
    "Not Potable + Normal (Disagree)": int((~is_pot & ~is_anom).sum()),
    "Not Potable + Anomaly": int((~is_pot & is_anom).sum()),
}
print("Classifier vs IsolationForest Breakdown (Test Set):", breakdown)
print(
    "Why they disagree: Supervised classification learns boundary splits between Potability 0/1 inside dense "
    "data regions, whereas IsolationForest ignores Potability labels and flags geometrically isolated outliers."
)

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"], ax=axes[0])
axes[0].set_title(f"{best_name} Confusion Matrix (th={best_thresh})")

for name, (fpr, tpr, auc_v) in roc_curves.items():
    axes[1].plot(fpr, tpr, label=f"{name} ({auc_v:.3f})")
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_title("Unseen Test ROC Curves")
axes[1].legend(fontsize=7)

axes[2].bar(list(breakdown.keys()), list(breakdown.values()), color=["#16a34a", "#7c3aed", "#f59e0b", "#dc2626"])
axes[2].set_title("Classifier vs IsolationForest Agreement")
axes[2].tick_params(axis="x", rotation=18)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Step 5 — Save Trained Classifier & Anomaly Artifacts

# %%
joblib.dump(best_clf, ARTIFACTS_DIR / "member2_classifier.joblib")
joblib.dump(anomaly_pipe, ARTIFACTS_DIR / "member2_anomaly.joblib")
print("Saved Member 2 pipelines -> artifacts/member2_classifier.joblib & member2_anomaly.joblib")
