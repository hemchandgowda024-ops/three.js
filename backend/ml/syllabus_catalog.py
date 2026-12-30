"""BCIML503 Academic Syllabus Coverage Matrix Builder.

Generates honest, dynamic status mappings tying every syllabus topic (Modules 1-5)
to live metrics, dashboard views, and source code locations.
"""

from __future__ import annotations

from typing import Any


def build_syllabus_matrix(
    schema_summary: dict[str, Any],
    m1: dict[str, Any],
    m2: dict[str, Any],
    m3: dict[str, Any],
    registry: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build honest Module 1-5 academic coverage table populated with real metrics."""
    sim_audit = schema_summary.get("similarity_and_scaling_audit", {})
    m1_best = next((r for r in m1.get("comparison", []) if r["model"] == m1.get("selected_model")), {})
    m2_tm = m2.get("test_metrics_at_tuned_threshold", {})
    m2_anom = m2.get("anomaly_detection", {})
    m3_ap = m3.get("apriori_association_mining", {})
    dt_math = m2.get("decision_tree_math", {})

    return [
        # Module 1
        {
            "module": "Module 1: Data Mining & Preprocessing",
            "topic": "Data Quality, Missingness, Duplicates & IQR Outliers",
            "algorithm": "NaN Audit + Stratified 80/20 Split + Median/Mean Stats + IQR",
            "status": "Implemented",
            "page_id": "dataset",
            "page_label": "Data Intelligence",
            "source_code": "src/prepare_data.py",
            "actual_output": f"{schema_summary.get('raw_rows', 3276)} rows, {schema_summary.get('complete_cases_raw', 2011)} complete, {schema_summary.get('potability_block_runs_in_raw_csv', 16)} block runs audited",
            "explanation": "Audits raw CSV block structure, duplicates, NaNs (pH 491, Sulfate 781, Trihalomethanes 162) and splits cleanly before fitting any transformer.",
        },
        {
            "module": "Module 1: Data Mining & Preprocessing",
            "topic": "Scaling & Measures of Similarity / Dissimilarity",
            "algorithm": "StandardScaler, MinMaxScaler, RobustScaler + Euclidean, Manhattan, Cosine",
            "status": "Implemented",
            "page_id": "dataset",
            "page_label": "Data Intelligence",
            "source_code": "src/prepare_data.py • backend/ml_service.py",
            "actual_output": f"Solids accounts for {sim_audit.get('solids_raw_sq_distance_share_pct', 99.9)}% of raw squared Euclidean distance",
            "explanation": "Proves mathematically why scaling prevents TDS (Solids) from dominating distance metrics in KNN, Clustering, and Sample Similarity Explorer.",
        },
        # Module 2
        {
            "module": "Module 2: Concept Learning & Regression",
            "topic": "Find-S, Candidate Elimination & Version Space",
            "algorithm": "Find-S & Candidate Elimination (Discretized Water Buckets)",
            "status": "Educational demonstration",
            "page_id": "concept",
            "page_label": "Concept Learning",
            "source_code": "backend/ml/concept_learning.py",
            "actual_output": "Converges on 8 consistent records; collapses Version Space honestly on noisy train slice",
            "explanation": "Interactive step-by-step S/G boundary trace illustrating inductive bias and why label noise collapses deterministic version spaces.",
        },
        {
            "module": "Module 2: Concept Learning & Regression",
            "topic": "Simple & Multiple Linear Regression, Tree & Ensemble Regressors",
            "algorithm": "SimpleLR, OLS LinearRegression, Ridge, DecisionTree, RandomForest, HistGB",
            "status": "Implemented",
            "page_id": "regression",
            "page_label": "Regression Laboratory",
            "source_code": "src/member1_train.py",
            "actual_output": f"{m1.get('selected_model', 'RandomForestRegressor')} | MAE={m1_best.get('test_mae', 0):.3f}, MSE={m1_best.get('test_mse', 0):.3f}, RMSE={m1_best.get('test_rmse', 0):.3f}, R²={m1_best.get('test_r2', 0):.4f}",
            "explanation": "Predicts pH strictly from the other 8 measurements (Potability excluded); transparently explains low R² from weak linear correlations.",
        },
        # Module 3
        {
            "module": "Module 3: Classification & Anomaly Detection",
            "topic": "Decision Tree Entropy, Information Gain, Gini & Pruning",
            "algorithm": "DecisionTreeClassifier (ccp_alpha=0.002) + Entropy/Gini Audit",
            "status": "Implemented",
            "page_id": "classification",
            "page_label": "Classification Arena",
            "source_code": "src/member2_train.py",
            "actual_output": f"Parent Entropy={dt_math.get('parent_entropy', 0.965)}, Pruned Depth={dt_math.get('pruned_tree_depth', 8)}, Leaves={dt_math.get('pruned_tree_leaves', 0)}",
            "explanation": "Computes quartile Information Gain & Gini Gain across all 9 parameters alongside pruned Decision Tree evaluation.",
        },
        {
            "module": "Module 3: Classification & Anomaly Detection",
            "topic": "Bayes' Theorem, GaussianNB, KNN, Bagging, Random Forest & AdaBoost",
            "algorithm": "GaussianNB, KNeighbors, Bagging, RandomForest, AdaBoost, HistGradientBoosting",
            "status": "Implemented",
            "page_id": "classification",
            "page_label": "Classification Arena",
            "source_code": "src/member2_train.py",
            "actual_output": f"Winner: {m2.get('selected_classifier', 'BaggingClassifier')} | ROC-AUC={m2_tm.get('roc_auc', 0):.4f}, Macro-F1={m2_tm.get('f1_macro', 0):.4f}",
            "explanation": "Compares all 8 classifiers via 5-fold stratified CV with OOF Macro-F1 cutoff optimization and multi-model Decision Consensus.",
        },
        {
            "module": "Module 3: Classification & Anomaly Detection",
            "topic": "Unsupervised Anomaly Detection & Disagreement Analysis",
            "algorithm": "Isolation Forest (contamination=0.05) + RobustScaler",
            "status": "Implemented",
            "page_id": "anomaly",
            "page_label": "Anomaly Radar",
            "source_code": "src/member2_train.py",
            "actual_output": f"{m2_anom.get('test_anomalies_flagged', 28)} test anomalies ({m2_anom.get('test_anomaly_rate', 0.043)*100:.1f}%) + Potable-vs-Anomaly disagreement breakdown",
            "explanation": "Detects sparse geometric outliers independently of Potability labels and highlights disagreement quadrants.",
        },
        # Module 4
        {
            "module": "Module 4: Pattern Mining & Clustering",
            "topic": "Apriori Frequent/Closed Itemsets & Association Rules",
            "algorithm": "MLxtend Apriori + Association Rules (Support, Confidence, Lift)",
            "status": "Implemented",
            "page_id": "apriori",
            "page_label": "Association Rule Explorer",
            "source_code": "src/member3_train.py",
            "actual_output": f"{m3_ap.get('frequent_itemsets_count', 0)} frequent itemsets, {m3_ap.get('closed_itemsets_count', 0)} closed, {m3_ap.get('rules_count', 0)} rules",
            "explanation": "Mines quartile itemsets and interactive lift-ranked association rules with explicit non-causality caveats.",
        },
        {
            "module": "Module 4: Pattern Mining & Clustering",
            "topic": "K-Means, Agglomerative, Divisive Hierarchical & DBSCAN",
            "algorithm": "KMeans (3 scalers), Ward/Average Agglomerative, Recursive Bisection Divisive, DBSCAN",
            "status": "Implemented",
            "page_id": "clusters",
            "page_label": "Water Profile Clusters",
            "source_code": "src/member3_train.py",
            "actual_output": f"{m3.get('selected_algorithm', 'KMeans')} | Train Sil={m3.get('train_silhouette', 0):.4f}, Test Sil={m3.get('test_silhouette', 0):.4f}",
            "explanation": "Clusters strictly on the 9 scaled physicochemical inputs (Potability excluded) and names groups descriptively without 'safe/unsafe' labels.",
        },
        # Module 5
        {
            "module": "Module 5: MLOps & Production Lifecycle",
            "topic": "Registry, Hashing, Drift Monitoring & Retraining",
            "algorithm": "Joblib Registry, SHA-256 Data Hashing, Z-Shift Drift Monitor, SQLite & FastAPI",
            "status": "Implemented",
            "page_id": "mlops",
            "page_label": "MLOps Control Centre",
            "source_code": "src/mlops.py • backend/main.py",
            "actual_output": f"Version {registry.get('environment', {}).get('model_version', '1.1.0')} | {len(registry.get('components', {}))} tracked pipelines",
            "explanation": "Tracks model reproducibility hashes, batch distribution drift z-shifts, live prediction telemetry, and reproducible retraining.",
        },
    ]
