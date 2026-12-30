"""Member 1 – Water-Parameter Prediction (Regression).

Predicts a selected continuous water-quality parameter (`ph` by default) from the remaining
eight physicochemical measurements, excluding `Potability` to prevent target leakage.
Compares Dummy baseline, Ridge, RandomForestRegressor, and HistGradientBoostingRegressor,
reports MAE, RMSE, and R^2 on both 5-fold CV and the unseen holdout split, and persists
a scikit-learn Pipeline via joblib.
"""

from __future__ import annotations

import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    DEFAULT_REG_TARGET,
    FEATURE_NAMES,
    MEMBER1_MODEL_PATH,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.mlops import log_experiment_run


def build_candidates(top_single_feature: str = "Hardness") -> dict[str, Pipeline]:
    """Return regression pipelines covering Simple Linear, Multiple Linear (OLS/Ridge), Decision Tree, and ensembles."""
    return {
        "DummyMedian": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyRegressor(strategy="median")),
        ]),
        "SimpleLinearRegression": Pipeline([
            (
                "single_feature",
                ColumnTransformer([
                    (
                        "pick",
                        Pipeline([
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", RobustScaler()),
                        ]),
                        [top_single_feature],
                    )
                ]),
            ),
            ("model", LinearRegression()),
        ]),
        "LinearRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
            ("model", LinearRegression()),
        ]),
        "DecisionTreeRegressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", DecisionTreeRegressor(max_depth=6, min_samples_leaf=12, random_state=RANDOM_STATE)),
        ]),
        "Ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForestRegressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=250,
                    max_depth=8,
                    min_samples_leaf=5,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]),
        "HistGradientBoostingRegressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_depth=4,
                    learning_rate=0.05,
                    min_samples_leaf=25,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
    }


def evaluate_regression(target: str = DEFAULT_REG_TARGET) -> dict:
    """Train, cross-validate, compare, and persist Member 1 regression model."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    input_features = [f for f in FEATURE_NAMES if f != target]

    # Drop rows with missing ground-truth target rather than inventing synthetic target labels.
    train_sub = train_df.dropna(subset=[target]).reset_index(drop=True)
    test_sub = test_df.dropna(subset=[target]).reset_index(drop=True)

    X_train, y_train = train_sub[input_features], train_sub[target]
    X_test, y_test = test_sub[input_features], test_sub[target]

    linearity_audit = [
        {
            "feature": feat,
            "pearson_r": float(train_sub[[feat, target]].corr(method="pearson").iloc[0, 1]),
            "spearman_rho": float(train_sub[[feat, target]].corr(method="spearman").iloc[0, 1]),
        }
        for feat in input_features
    ]
    linearity_audit.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)
    top_single_feature = linearity_audit[0]["feature"]

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates(top_single_feature=top_single_feature)

    results = []
    fitted_models = {}
    for name, pipe in candidates.items():
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "mse": "neg_mean_squared_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        fitted_models[name] = pipe

        results.append({
            "model": name,
            "cv_mae": float(-cv_scores["test_mae"].mean()),
            "cv_mse": float(-cv_scores["test_mse"].mean()),
            "cv_rmse": float(-cv_scores["test_rmse"].mean()),
            "cv_r2": float(cv_scores["test_r2"].mean()),
            "test_mae": float(mean_absolute_error(y_test, preds)),
            "test_mse": float(mean_squared_error(y_test, preds)),
            "test_rmse": float(root_mean_squared_error(y_test, preds)),
            "test_r2": float(r2_score(y_test, preds)),
        })

    # Select best genuine ML regressor by lowest 5-fold CV RMSE (without peeking at test set).
    ml_results = [r for r in results if r["model"] != "DummyMedian"]
    best_row = min(ml_results, key=lambda r: r["cv_rmse"])
    best_name = best_row["model"]
    best_pipe = fitted_models[best_name]
    best_preds = best_pipe.predict(X_test)

    # Permutation importance on held-out test set for explainability
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
    )
    importances = {
        feat: float(val)
        for feat, val in sorted(
            zip(input_features, perm.importances_mean),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MEMBER1_MODEL_PATH)
    joblib.dump(best_pipe, MODELS_DIR / MEMBER1_MODEL_PATH.name)

    # Module 2: Linearity & Correlation + Validation of Regression Methods diagnostics
    residuals = y_test.to_numpy() - best_preds
    hist_counts, hist_edges = np.histogram(residuals, bins=12)
    residual_histogram = [
        {"bin": f"{hist_edges[i]:.2f}..{hist_edges[i+1]:.2f}", "mid": round(float((hist_edges[i] + hist_edges[i+1]) / 2), 2), "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]
    test_scatter_points = [
        {
            "sample_id": int(test_sub.iloc[i]["sample_id"]),
            "actual": round(float(y_test.iloc[i]), 3),
            "predicted": round(float(best_preds[i]), 3),
            "residual": round(float(residuals[i]), 3),
        }
        for i in range(0, len(test_sub), max(1, len(test_sub) // 160))
    ]
    residual_validation = {
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
        "residual_skewness": float(skew(residuals)),
        "inductive_bias_note": (
            "LinearRegression / Ridge assume a global hyperplane linear inductive bias; "
            "RandomForest and HistGradientBoosting use axis-aligned recursive partitioning, "
            "capturing weak non-linear interactions where global linearity fails."
        ),
    }

    save_plots(results, y_test.to_numpy(), best_preds, importances, target, best_name)

    metrics_payload = {
        "member": "Member 1 - Water-Parameter Prediction",
        "target_feature": target,
        "simple_linear_feature": top_single_feature,
        "input_features": input_features,
        "train_non_null_rows": int(len(train_sub)),
        "test_non_null_rows": int(len(test_sub)),
        "excluded_columns": ["Potability (target leakage guard)", "sample_id"],
        "selected_model": best_name,
        "selection_criterion": "Lowest 5-fold CV RMSE among ML regressors",
        "comparison": results,
        "linearity_and_correlation_train": linearity_audit,
        "residual_validation_test": residual_validation,
        "residual_histogram": residual_histogram,
        "test_scatter_points": test_scatter_points,
        "test_permutation_importance": importances,
        "interpretation_note": (
            f"Predicting {target} from the remaining 8 physicochemical indicators yields low R^2 "
            "across both linear and tree-ensemble models because the public dataset exhibits weak "
            "cross-parameter coupling (max |r| <= 0.17). Predictions serve only as a rough reference "
            "estimate when a reading is missing or for flagging large measurement discrepancies."
        ),
        "artifact_path": str(MEMBER1_MODEL_PATH),
    }

    metrics_path = METRICS_DIR / "member1_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    log_experiment_run(
        "member1_regression",
        {
            "target_feature": target,
            "selected_model": best_name,
            "test_mae": float(mean_absolute_error(y_test, best_preds)),
            "test_rmse": float(root_mean_squared_error(y_test, best_preds)),
            "test_r2": float(r2_score(y_test, best_preds)),
        },
    )

    return metrics_payload


def save_plots(
    results: list[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    importances: dict[str, float],
    target: str,
    best_name: str,
) -> None:
    """Save Member 1 model comparison, predicted-vs-actual, and residual diagnostic plots."""
    # Plot 1: Model comparison
    df_res = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    df_res.plot(x="model", y=["cv_mae", "test_mae"], kind="bar", ax=axes[0], rot=18)
    axes[0].set_title(f"Member 1 ({target}) - MAE Comparison")
    axes[0].set_ylabel("MAE")
    axes[0].set_xlabel("")

    df_res.plot(x="model", y=["cv_rmse", "test_rmse"], kind="bar", ax=axes[1], rot=18)
    axes[1].set_title(f"Member 1 ({target}) - RMSE Comparison")
    axes[1].set_ylabel("RMSE")
    axes[1].set_xlabel("")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "member1_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Actual vs Predicted + Feature Permutation Importance
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(y_true, y_pred, alpha=0.45, color="#2563eb", edgecolors="none")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.2, label="Ideal y = x")
    axes[0].set_title(f"{best_name}: Actual vs Predicted {target} (Test Set)")
    axes[0].set_xlabel(f"Actual {target}")
    axes[0].set_ylabel(f"Predicted {target}")
    axes[0].legend()

    imp_s = pd.Series(importances).sort_values(ascending=True)
    imp_s.plot(kind="barh", ax=axes[1], color="#0891b2")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Test Permutation Importance (RMSE Increase)")
    axes[1].set_xlabel("Mean RMSE Change When Permuted")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "member1_pred_vs_actual.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    target_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REG_TARGET
    summary = evaluate_regression(target=target_arg)
    print(f"Selected Member 1 model: {summary['selected_model']} (target={summary['target_feature']})")
    for row in summary["comparison"]:
        print(
            f"  {row['model']:30s} | CV RMSE={row['cv_rmse']:.4f}, R2={row['cv_r2']:.4f} "
            f"| Test MAE={row['test_mae']:.4f}, RMSE={row['test_rmse']:.4f}, R2={row['test_r2']:.4f}"
        )
