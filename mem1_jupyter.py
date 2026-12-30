# %% [markdown]
# # Member 1 — Water-Parameter Prediction (`ph` Regression)
# **Project JalRakshak | BCIML503 Module 2 (Linearity, Regression & Validation)**
#
# - Predicts continuous `ph` from the other 8 physicochemical attributes (`Potability` excluded to prevent leakage).
# - Compares `DummyMedian`, `LinearRegression`, `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor`.
# - Reports **MAE, RMSE, and R^2** plus linearity & residual validation checks, plots results inline, and saves `artifacts/member1_regressor.joblib`.

# %%
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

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
TARGET_REG = "ph"
INPUT_FEATURES = [f for f in FEATURE_NAMES if f != TARGET_REG]

DATA_PATH = (
    Path("data/raw/water_potability.csv")
    if Path("data/raw/water_potability.csv").exists()
    else Path("water_potability.csv")
)
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ### Step 1 — Load Data & Canonical Stratified Split (Drop Missing Target Rows Only)

# %%
df = pd.read_csv(DATA_PATH)
train_raw, test_raw = train_test_split(
    df,
    test_size=0.2,
    stratify=df["Potability"],
    shuffle=True,
    random_state=RANDOM_STATE,
)

# Never train or evaluate on imputed ground-truth target labels
train_sub = train_raw.dropna(subset=[TARGET_REG]).reset_index(drop=True)
test_sub = test_raw.dropna(subset=[TARGET_REG]).reset_index(drop=True)

X_train, y_train = train_sub[INPUT_FEATURES], train_sub[TARGET_REG]
X_test, y_test = test_sub[INPUT_FEATURES], test_sub[TARGET_REG]

print(f"Target: {TARGET_REG} | Train non-null rows: {len(train_sub)} | Test non-null rows: {len(test_sub)}")

# %% [markdown]
# ### Step 2 — Module 2: Linearity & Correlation Check (Training Split Only)

# %%
linearity_rows = []
for feat in INPUT_FEATURES:
    linearity_rows.append({
        "feature": feat,
        "pearson_r": round(float(train_sub[[feat, TARGET_REG]].corr(method="pearson").iloc[0, 1]), 4),
        "spearman_rho": round(float(train_sub[[feat, TARGET_REG]].corr(method="spearman").iloc[0, 1]), 4),
    })
linearity_df = pd.DataFrame(linearity_rows).sort_values("pearson_r", key=lambda s: s.abs(), ascending=False)
print(linearity_df.to_string(index=False))

# %% [markdown]
# ### Step 3 — Train & Compare Regression Models (5-Fold CV + Unseen Holdout)

# %%
candidates = {
    "DummyMedian": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyRegressor(strategy="median")),
    ]),
    "LinearRegression": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", RobustScaler()),
        ("model", LinearRegression()),
    ]),
    "Ridge": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", RobustScaler()),
        ("model", Ridge(alpha=10.0)),
    ]),
    "RandomForestRegressor": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestRegressor(n_estimators=250, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
    "HistGradientBoostingRegressor": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, min_samples_leaf=25, l2_regularization=1.0, random_state=RANDOM_STATE)),
    ]),
}

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []
fitted_models = {}

for name, pipe in candidates.items():
    cv_scores = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    fitted_models[name] = pipe
    results.append({
        "model": name,
        "cv_mae": round(float(-cv_scores["test_mae"].mean()), 4),
        "cv_rmse": round(float(-cv_scores["test_rmse"].mean()), 4),
        "cv_r2": round(float(cv_scores["test_r2"].mean()), 4),
        "test_mae": round(float(mean_absolute_error(y_test, preds)), 4),
        "test_rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
        "test_r2": round(float(r2_score(y_test, preds)), 4),
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

best_row = min([r for r in results if r["model"] != "DummyMedian"], key=lambda r: r["cv_rmse"])
best_name = best_row["model"]
best_pipe = fitted_models[best_name]
best_preds = best_pipe.predict(X_test)
print(f"\nSelected Member 1 model: {best_name}")

# %% [markdown]
# ### Step 4 — Validation of Regression Residuals, Feature Importance & Inline Plots

# %%
residuals = y_test.to_numpy() - best_preds
print(
    f"Residual stats (test): mean={np.mean(residuals):+.4f}, "
    f"std={np.std(residuals):.4f}, skewness={skew(residuals):.4f}"
)

perm = permutation_importance(
    best_pipe, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="neg_root_mean_squared_error"
)
imp_s = pd.Series(perm.importances_mean, index=INPUT_FEATURES).sort_values(ascending=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
results_df.plot(x="model", y=["cv_rmse", "test_rmse"], kind="bar", ax=axes[0], rot=22)
axes[0].set_title(f"Member 1 ({TARGET_REG}) RMSE Comparison")
axes[0].set_xlabel("")

axes[1].scatter(y_test, best_preds, alpha=0.45, color="#2563eb", edgecolors="none")
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
axes[1].plot(lims, lims, "r--", linewidth=1.2)
axes[1].set_title(f"{best_name}: Actual vs Predicted {TARGET_REG}")
axes[1].set_xlabel(f"Actual {TARGET_REG}")
axes[1].set_ylabel(f"Predicted {TARGET_REG}")

imp_s.plot(kind="barh", ax=axes[2], color="#0891b2")
axes[2].axvline(0, color="black", linewidth=0.8)
axes[2].set_title("Test Permutation Importance (RMSE Change)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Step 5 — Save Trained Pipeline Artifact & Test Inference

# %%
out_path = ARTIFACTS_DIR / "member1_regressor.joblib"
joblib.dump(best_pipe, out_path)
loaded_reg = joblib.load(out_path)
sample_pred = float(loaded_reg.predict(X_test.iloc[[0]])[0])
print(f"Saved -> {out_path} | Sample 0 Actual {TARGET_REG}={y_test.iloc[0]:.3f}, Predicted={sample_pred:.3f}")
