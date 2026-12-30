# Project JalRakshak — Presentation Outline, BCIML503 Viva Q&A & Ethics Summary

## 1. Six-Slide Presentation Guide (~5 Minutes + Live Demo)

### Slide 1 — Problem Statement & Social Impact (`CO5`)
- **Context**: Municipal officials struggle to triage multi-parameter water test logs quickly for follow-up lab testing.
- **Solution**: **Project JalRakshak** combines continuous parameter regression, 7-algorithm Potability screening, `IsolationForest` anomaly detection, clustering + `Apriori` association mining, and MLOps drift monitoring.
- **Boundary**: Screening prioritization only — **not official BIS/WHO/EPA drinking-water certification**.

### Slide 2 — Module 1 Data Quality, Similarity & Leakage Audit (`CO1`)
- **Dataset**: `3,276` samples × `10` columns (`9` continuous interval/ratio parameters + nominal binary `Potability`: `61%` class `0`, `39%` class `1`).
- **3 Critical Fixes**:
  1. `Potability` appears in `16` contiguous sorted blocks → canonical **80/20 stratified shuffled split** (`2,620` train / `656` test).
  2. `1,265` rows (38.6%) miss `Sulfate` (`781`), `ph` (`491`), or `Trihalomethanes` (`162`) → median imputation + missingness indicators **inside `Pipeline`s fit on train only**.
  3. **Module 1 Distance Proof**: Before scaling, `Solids` accounts for **`100.00%`** of raw squared Euclidean centroid distance (`496.09` raw vs `0.0803` standardized), proving why `StandardScaler`/`RobustScaler` is required for k-NN, K-Means, Agglomerative clustering, and DBSCAN.

### Slide 3 — Module 2 Regression & Module 4 Clustering + Apriori (`CO2`, `CO3`)
- **Member 1 (Module 2 — Regression)**: Compared `DummyMedian`, OLS `LinearRegression`, `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` for `ph` (`2,233` train / `552` test non-null rows). `RandomForestRegressor` achieved lowest CV RMSE (`1.5796`; `Test MAE = 1.2284`, `RMSE = 1.6027`, `R² = 0.0007`), evaluated with Pearson/Spearman linearity checks and residual skewness validation.
- **Member 3 (Module 4 — Clustering + Apriori)**: Benchmarked `KMeans` (`K=2..8`), `AgglomerativeClustering` (Ward & Average + Ward dendrogram), and `DBSCAN`. Selected `KMeans (k=2, RobustScaler)` (`Train Silhouette = 0.0971`, `Test Silhouette = 0.0923`) with non-judgmental chemical profiles. Pure-Python `Apriori` (`min_support=0.04`, `min_confidence=0.55`) mined `213` frequent itemsets (`213` closed) and `15` rules (top rule `Solids=High & Sulfate=Low -> Potability=1`, `Confidence = 0.6158`, `Lift = 1.5787`).

### Slide 4 — Module 3 Multi-Family Classification & Anomaly Disagreement (`CO2`, `CO3`)
- Evaluated **all 7 Module 3 families** via 5-fold stratified CV: `LogisticRegression` (`0.498`), `GaussianNB` (`0.588`), `DecisionTreePruned` (`0.608`), `KNeighborsClassifier` (`0.648`), `HistGradientBoostingClassifier` (`0.663`), `RandomForestClassifier` (`0.687`), and winning **`BaggingClassifier`** (`CV ROC-AUC = 0.6905`).
- With OOF-tuned probability threshold `0.49`: **`Test ROC-AUC = 0.6811`**, **`Macro-F1 = 0.6152`**, `Accuracy = 0.6524`, `Recall(0) = 0.790`, `Recall(1) = 0.438`, Confusion Matrix `[[316, 84], [144, 112]]`.
- **Disagreement Insight**: On unseen test rows, `IsolationForest` (`28` flagged anomalies, `4.27%`) finds `13` `Potable + Anomaly` samples (unusual extreme feature combinations needing lab checks) and `445` `Not Potable + Normal` samples (bulk non-potable records invisible to novelty detectors alone).

### Slide 5 — Member 4 Productionization, MLOps & Live Demo (`CO4`, `CO5`)
- **Module 5 MLOps**: Pre-trained `.joblib` artifacts loaded cleanly without retraining; [mlops_registry.json](../artifacts/mlops_registry.json) tracks SHA-256 data checksums (`model_version = 1.1.0-bciml503`); Tab 2 runs real-time batch z-shift & out-of-range drift monitoring.
- **Live Walkthrough**: Single sample screening (`#285` disagreement case), missing-sensor fallback (`ph`/`Sulfate` blank), negative input rejection (`ph = -5`), Batch CSV + drift monitor, Module 3/4 plots, and MLOps provenance.

---

## 2. Exam / Viva Q&A (BCIML503 Modules 1–5)
1. **Module 1 (Types of Data & Distance)**: *Continuous interval (`ph`) vs ratio features (`Hardness`..`Turbidity`) vs nominal binary `Potability`; scaling prevents high-variance `Solids` from dominating Euclidean/Manhattan distances.*
2. **Module 2 (Inductive Bias & Linear Validation)**: *`LinearRegression`/`Ridge` impose global linearity; tree ensembles partition axis-aligned subspaces. Low R² (`0.0007`) is verified via residual mean/std/skewness and weak Pearson/Spearman correlations.*
3. **Module 3 (Bagging vs Single Pruned Tree vs Bayes vs k-NN vs Boosting)**: *`BaggingClassifier` reduces the high variance of individual Decision Trees (`0.608` -> `0.691` CV ROC-AUC) and outperforms `GaussianNB` (strong conditional independence assumption violated) and distance-based `k-NN` (`0.648`).*
4. **Module 4 (Clustering Comparison & Apriori)**: *`DBSCAN` collapses bulk data into 1 cluster without `.predict()`; `AgglomerativeClustering` (Average linkage) creates degenerate size-1 singleton clusters (`min_cluster_size = 1`), whereas Ward (`k=2`) aligns smoothly with `KMeans (k=2)` while `KMeans` supports instant unseen-sample `.predict()`. Apriori mines closed itemsets and high-lift quartile rules.*
5. **Module 5 (Reproducibility & Monitoring)**: *Tracked environment/library versions, raw & split SHA-256 hashes, batch input drift via z-shift, automated pytest verification, and strict governance disclaimers.*
