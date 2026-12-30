"""Member 2 – Potability Classification and Anomaly Detection.

Builds two separate models strictly from the nine physicochemical measurements:
1. Supervised Potability classifier comparing LogisticRegression, RandomForestClassifier,
   ExtraTreesClassifier, and HistGradientBoostingClassifier via stratified 5-fold CV, with
   leak-free threshold optimization on out-of-fold training probabilities.
2. Unsupervised IsolationForest anomaly detector trained without the target label to flag
   statistically unusual samples.

Outputs comparison metrics, agreement/disagreement diagnostics, saved .joblib pipelines,
and diagnostic plots.
"""

from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    FEATURE_NAMES,
    MEMBER2_ANOMALY_PATH,
    MEMBER2_CLF_PATH,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    TARGET_CLASS,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.mlops import log_experiment_run


def build_classifier_candidates() -> dict[str, Pipeline]:
    """Return classification pipelines covering BCIML503 Module 3 algorithms."""
    return {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "DecisionTreePruned": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=8,
                    ccp_alpha=0.002,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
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
            (
                "model",
                BaggingClassifier(
                    estimator=DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=RANDOM_STATE),
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]),
        "RandomForestClassifier": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=350,
                    max_depth=14,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]),
        "AdaBoostClassifier": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=RANDOM_STATE),
                    n_estimators=120,
                    learning_rate=0.5,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
        "HistGradientBoostingClassifier": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=5,
                    learning_rate=0.05,
                    max_iter=200,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),
    }


def tune_decision_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> tuple[float, float]:
    """Select probability threshold on out-of-fold training predictions maximizing Macro-F1."""
    best_thresh = 0.50
    best_macro_f1 = -1.0
    for thresh in np.arange(0.30, 0.66, 0.01):
        preds = (oof_probs >= thresh).astype(int)
        score = f1_score(y_true, preds, average="macro")
        if score > best_macro_f1:
            best_macro_f1 = float(score)
            best_thresh = float(round(thresh, 2))
    return best_thresh, best_macro_f1


def train_and_evaluate() -> dict:
    """Train classifier + IsolationForest, analyze disagreements, and export artifacts."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    X_train, y_train = train_df[FEATURE_NAMES], train_df[TARGET_CLASS]
    X_test, y_test = test_df[FEATURE_NAMES], test_df[TARGET_CLASS]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_classifier_candidates()

    clf_comparison = []
    roc_curves = {}
    fitted_clfs = {}

    for name, pipe in candidates.items():
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "f1_macro": "f1_macro",
                "f1_pos": "f1",
                "precision_pos": "precision",
                "recall_pos": "recall",
                "accuracy": "accuracy",
            },
        )
        pipe.fit(X_train, y_train)
        fitted_clfs[name] = pipe

        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_preds_05 = (test_probs >= 0.50).astype(int)
        fpr, tpr, _ = roc_curve(y_test, test_probs)
        roc_curves[name] = (fpr, tpr, float(roc_auc_score(y_test, test_probs)))

        clf_comparison.append({
            "model": name,
            "cv_roc_auc": float(cv_scores["test_roc_auc"].mean()),
            "cv_f1_macro": float(cv_scores["test_f1_macro"].mean()),
            "cv_f1_potable": float(cv_scores["test_f1_pos"].mean()),
            "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
            "test_f1_macro_at_05": float(f1_score(y_test, test_preds_05, average="macro")),
            "test_f1_potable_at_05": float(f1_score(y_test, test_preds_05)),
            "test_precision_potable_at_05": float(precision_score(y_test, test_preds_05, zero_division=0)),
            "test_recall_potable_at_05": float(recall_score(y_test, test_preds_05, zero_division=0)),
            "test_accuracy_at_05": float(accuracy_score(y_test, test_preds_05)),
        })

    # Select winner purely by 5-fold CV ROC-AUC on training set (no test leakage)
    best_row = max(clf_comparison, key=lambda r: r["cv_roc_auc"])
    best_name = best_row["model"]
    best_clf = fitted_clfs[best_name]

    # Compute Module 3 Decision Tree Entropy, Information Gain, Gini Index & Bayes' Theorem priors on train split
    def _entropy(y_arr: np.ndarray) -> float:
        if len(y_arr) == 0:
            return 0.0
        p1 = float(np.mean(y_arr == 1))
        p0 = 1.0 - p1
        return float(-sum(p * np.log2(p) for p in (p0, p1) if p > 0))

    def _gini(y_arr: np.ndarray) -> float:
        if len(y_arr) == 0:
            return 0.0
        p1 = float(np.mean(y_arr == 1))
        return float(1.0 - (p1 ** 2 + (1.0 - p1) ** 2))

    base_ent = _entropy(y_train.to_numpy())
    base_gini = _gini(y_train.to_numpy())
    attribute_selection_audit = []
    for feat in FEATURE_NAMES:
        s = train_df[feat].fillna(train_df[feat].median())
        bins = pd.qcut(s, q=4, duplicates="drop")
        cond_ent = 0.0
        cond_gini = 0.0
        for _, grp_idx in bins.groupby(bins, observed=True).groups.items():
            sub_y = y_train.iloc[list(grp_idx)].to_numpy()
            w = len(sub_y) / len(y_train)
            cond_ent += w * _entropy(sub_y)
            cond_gini += w * _gini(sub_y)
        attribute_selection_audit.append({
            "feature": feat,
            "information_gain": round(float(base_ent - cond_ent), 5),
            "gini_gain": round(float(base_gini - cond_gini), 5),
            "split_entropy": round(float(cond_ent), 5),
        })
    attribute_selection_audit.sort(key=lambda r: r["information_gain"], reverse=True)

    dt_model = fitted_clfs["DecisionTreePruned"].named_steps["model"]
    decision_tree_math = {
        "parent_entropy": round(base_ent, 5),
        "parent_gini": round(base_gini, 5),
        "pruned_tree_depth": int(dt_model.get_depth()),
        "pruned_tree_leaves": int(dt_model.get_n_leaves()),
        "ccp_alpha": 0.002,
        "attribute_ranking": attribute_selection_audit,
    }
    bayes_demo = {
        "prior_potable_1": round(float((y_train == 1).mean()), 4),
        "prior_non_potable_0": round(float((y_train == 0).mean()), 4),
        "feature_means_potable": {f: round(float(X_train[y_train == 1][f].mean()), 3) for f in FEATURE_NAMES},
        "feature_means_non_potable": {f: round(float(X_train[y_train == 0][f].mean()), 3) for f in FEATURE_NAMES},
    }

    # Tune probability cutoff using out-of-fold probabilities on training data only
    oof_probs = cross_val_predict(
        build_classifier_candidates()[best_name],
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    tuned_threshold, cv_macro_f1_tuned = tune_decision_threshold(y_train.to_numpy(), oof_probs)

    test_probs = best_clf.predict_proba(X_test)[:, 1]
    test_preds_tuned = (test_probs >= tuned_threshold).astype(int)
    cm = confusion_matrix(y_test, test_preds_tuned)
    cls_report = classification_report(
        y_test,
        test_preds_tuned,
        target_names=["Not Potable (0)", "Potable (1)"],
        output_dict=True,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_clf, MEMBER2_CLF_PATH)
    joblib.dump(best_clf, MODELS_DIR / MEMBER2_CLF_PATH.name)
    consensus_path = MEMBER2_CLF_PATH.parent / "member2_consensus_clfs.joblib"
    joblib.dump(fitted_clfs, consensus_path)
    joblib.dump(fitted_clfs, MODELS_DIR / consensus_path.name)

    clf_perm = permutation_importance(
        best_clf,
        X_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
    )
    global_clf_importance = {
        feat: float(val)
        for feat, val in sorted(zip(FEATURE_NAMES, clf_perm.importances_mean), key=lambda x: x[1], reverse=True)
    }

    # Part B: Unsupervised Isolation Forest (fit strictly on training physicochemical features)
    anomaly_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        (
            "detector",
            IsolationForest(
                n_estimators=300,
                contamination=0.05,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ])
    anomaly_pipe.fit(X_train)
    joblib.dump(anomaly_pipe, MEMBER2_ANOMALY_PATH)
    joblib.dump(anomaly_pipe, MODELS_DIR / MEMBER2_ANOMALY_PATH.name)

    test_anomaly_flag = anomaly_pipe.predict(X_test)  # 1 = normal, -1 = anomaly
    test_anomaly_score = anomaly_pipe.decision_function(X_test)  # lower = more anomalous

    train_means = X_train.mean()
    train_stds = X_train.std().replace(0, 1.0)
    z_df = (X_test - train_means) / train_stds

    test_anomaly_records = []
    for i in range(len(test_df)):
        row_z = z_df.iloc[i].dropna()
        top_feat = str(row_z.abs().idxmax()) if not row_z.empty else FEATURE_NAMES[0]
        top_z = float(row_z[top_feat]) if top_feat in row_z else 0.0
        test_anomaly_records.append({
            "sample_id": int(test_df.iloc[i]["sample_id"]),
            "true_class": int(y_test.iloc[i]),
            "predicted_class": int(test_preds_tuned[i]),
            "potable_prob": round(float(test_probs[i]), 4),
            "anomaly_score": round(float(test_anomaly_score[i]), 4),
            "is_anomaly": bool(test_anomaly_flag[i] == -1),
            "top_deviation_feature": top_feat,
            "top_deviation_z": round(top_z, 2),
        })

    flagged_anomalies_table = sorted(
        [r for r in test_anomaly_records if r["is_anomaly"]],
        key=lambda r: r["anomaly_score"],
    )

    roc_curves_data = {}
    for model_name, (fpr_arr, tpr_arr, auc_val) in roc_curves.items():
        idxs = np.linspace(0, len(fpr_arr) - 1, num=min(40, len(fpr_arr)), dtype=int)
        roc_curves_data[model_name] = {
            "auc": round(float(auc_val), 4),
            "points": [{"fpr": round(float(fpr_arr[j]), 4), "tpr": round(float(tpr_arr[j]), 4)} for j in idxs],
        }

    is_anomaly = test_anomaly_flag == -1
    is_potable = test_preds_tuned == 1

    agreement_counts = {
        "potable_and_normal": int((is_potable & ~is_anomaly).sum()),
        "potable_and_anomaly_disagreement": int((is_potable & is_anomaly).sum()),
        "not_potable_and_normal_disagreement": int((~is_potable & ~is_anomaly).sum()),
        "not_potable_and_anomaly": int((~is_potable & is_anomaly).sum()),
    }

    # Grab concrete unseen sample IDs illustrating both disagreement modes for live demo testing
    disagreement_examples = {
        "potable_but_anomalous_sample_ids": test_df.loc[is_potable & is_anomaly, "sample_id"].head(5).tolist(),
        "not_potable_but_statistically_normal_sample_ids": test_df.loc[~is_potable & ~is_anomaly, "sample_id"].head(5).tolist(),
    }

    save_plots(
        cm=cm,
        roc_curves=roc_curves,
        agreement_counts=agreement_counts,
        anomaly_scores=test_anomaly_score,
        pred_labels=test_preds_tuned,
        best_name=best_name,
        threshold=tuned_threshold,
    )

    metrics_payload = {
        "member": "Member 2 - Potability Classification & Anomaly Detection",
        "features": FEATURE_NAMES,
        "selected_classifier": best_name,
        "selection_criterion": "Highest 5-fold CV ROC-AUC on training split",
        "decision_threshold": tuned_threshold,
        "cv_macro_f1_at_tuned_threshold": cv_macro_f1_tuned,
        "classifier_comparison": clf_comparison,
        "decision_tree_math": decision_tree_math,
        "bayes_theorem_demo": bayes_demo,
        "global_feature_importance": global_clf_importance,
        "roc_curves_data": roc_curves_data,
        "test_metrics_at_tuned_threshold": {
            "roc_auc": float(roc_auc_score(y_test, test_probs)),
            "accuracy": float(accuracy_score(y_test, test_preds_tuned)),
            "f1_macro": float(f1_score(y_test, test_preds_tuned, average="macro")),
            "precision_not_potable_0": float(cls_report["Not Potable (0)"]["precision"]),
            "recall_not_potable_0": float(cls_report["Not Potable (0)"]["recall"]),
            "f1_not_potable_0": float(cls_report["Not Potable (0)"]["f1-score"]),
            "precision_potable_1": float(cls_report["Potable (1)"]["precision"]),
            "recall_potable_1": float(cls_report["Potable (1)"]["recall"]),
            "f1_potable_1": float(cls_report["Potable (1)"]["f1-score"]),
            "confusion_matrix": cm.tolist(),
        },
        "anomaly_detection": {
            "algorithm": "IsolationForest",
            "contamination": 0.05,
            "train_anomalies_flagged": int((anomaly_pipe.predict(X_train) == -1).sum()),
            "test_anomalies_flagged": int(is_anomaly.sum()),
            "test_anomaly_rate": float(is_anomaly.mean()),
            "agreement_breakdown_on_test": agreement_counts,
            "disagreement_examples": disagreement_examples,
            "flagged_anomalies_table": flagged_anomalies_table,
            "test_scatter_sample": test_anomaly_records[::2],
            "why_they_disagree": (
                "Supervised Potability classification learns complex decision boundaries separating "
                "Potability=0 and Potability=1 inside dense feature regions, whereas unsupervised "
                "IsolationForest ignores class labels and measures geometric isolation in feature space. "
                "Therefore: (1) a sample can be classified as Not Potable (0) yet appear statistically "
                "common (Inlier) because many non-potable records lie near the bulk center of the distribution; "
                "and (2) a sample with extreme parameter combinations can be predicted Potable (1) yet be "
                "flagged as an Anomaly because it sits in a sparse tail region where extrapolating labels is risky."
            ),
        },
        "artifact_paths": {
            "classifier": str(MEMBER2_CLF_PATH),
            "anomaly_detector": str(MEMBER2_ANOMALY_PATH),
        },
    }

    with open(METRICS_DIR / "member2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    log_experiment_run(
        "member2_classification_anomaly",
        {
            "selected_classifier": best_name,
            "decision_threshold": tuned_threshold,
            "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
            "test_f1_macro": float(f1_score(y_test, test_preds_tuned, average="macro")),
            "test_anomaly_rate": float(is_anomaly.mean()),
            "candidates_evaluated": len(clf_comparison),
        },
    )

    return metrics_payload


def save_plots(
    cm: np.ndarray,
    roc_curves: dict,
    agreement_counts: dict,
    anomaly_scores: np.ndarray,
    pred_labels: np.ndarray,
    best_name: str,
    threshold: float,
) -> None:
    """Save confusion matrix, ROC curve comparison, and classifier-vs-anomaly plots."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0 (Flagged)", "Pred 1 (Potable)"],
        yticklabels=["True 0", "True 1"],
        ax=axes[0],
    )
    axes[0].set_title(f"{best_name} Confusion Matrix (th={threshold:.2f})")

    for name, (fpr, tpr, auc_val) in roc_curves.items():
        axes[1].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Chance (0.500)")
    axes[1].set_title("Unseen Test ROC Curves")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "member2_confusion_roc.png", dpi=150)
    plt.close(fig)

    # Plot 2: Classification vs Anomaly Agreement + Score Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    labels = [
        "Not Potable\n+ Normal",
        "Not Potable\n+ Anomaly",
        "Potable\n+ Normal",
        "Potable\n+ Anomaly",
    ]
    vals = [
        agreement_counts["not_potable_and_normal_disagreement"],
        agreement_counts["not_potable_and_anomaly"],
        agreement_counts["potable_and_normal"],
        agreement_counts["potable_and_anomaly_disagreement"],
    ]
    colors = ["#f59e0b", "#dc2626", "#16a34a", "#7c3aed"]
    axes[0].bar(labels, vals, color=colors)
    axes[0].set_title("Classifier vs IsolationForest on Test Set")
    axes[0].set_ylabel("Test Samples")
    for idx, v in enumerate(vals):
        axes[0].text(idx, v + 4, str(v), ha="center", fontsize=9)

    axes[1].hist(anomaly_scores[pred_labels == 0], bins=25, alpha=0.6, label="Pred 0 (Flagged)", color="#dc2626")
    axes[1].hist(anomaly_scores[pred_labels == 1], bins=25, alpha=0.6, label="Pred 1 (Potable)", color="#16a34a")
    axes[1].axvline(0.0, color="black", linestyle="--", label="Anomaly Threshold (0)")
    axes[1].set_title("IsolationForest Decision Score by Predicted Class")
    axes[1].set_xlabel("Decision Score (< 0 = Statistical Anomaly)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "member2_clf_vs_anomaly.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Selected Member 2 classifier: {summary['selected_classifier']} (threshold={summary['decision_threshold']})")
    tm = summary["test_metrics_at_tuned_threshold"]
    print(
        f"  Test ROC-AUC={tm['roc_auc']:.4f}, Macro-F1={tm['f1_macro']:.4f}, "
        f"Acc={tm['accuracy']:.4f}, Recall(0)={tm['recall_not_potable_0']:.4f}, Recall(1)={tm['recall_potable_1']:.4f}"
    )
    print("  Test Agreement/Disagreement:", summary["anomaly_detection"]["agreement_breakdown_on_test"])
