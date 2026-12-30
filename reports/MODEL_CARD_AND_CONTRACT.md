# JalRakshak AI — Model Card, Contracts & Component Ownership (`reports/`)

## 1. System Architecture
- **ML Pipelines (`src/` -> persisted to `models/` & `artifacts/`)**: Trained once via reproducible split (`random_state=42`); loaded at FastAPI startup without retraining.
- **FastAPI Backend (`backend/main.py`, `backend/ml_service.py`, `backend/explainer.py`, `backend/database.py`)**: Serves REST endpoints under `/api/*`, SQLite sample history (`data/jalrakshak_history.db`), XAI local sensitivity analysis, rule-based lab priority engine, What-If simulations, batch CSV validation & drift checks, and static React SPA assets.
- **React Command Centre (`frontend/`)**: Vite + React 19 + Tailwind CSS + Framer Motion + Recharts + Lucide React spanning 11 functional views + full-screen Hackathon Presentation Mode.

## 2. Input & Output Contracts
- **Canonical Input Features (`9` continuous parameters)**: `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity` (`null` supported via median imputation inside training pipelines; minimum 6 of 9 inputs for unified screening).
- **Member Ownership**:
  - **Member 1 (`Regression`)**: Target `ph`, 8 remaining predictors (`Potability` excluded). Evaluates MAE, RMSE, R², residuals (`member1_regressor.joblib`).
  - **Member 2 (`Classification + Anomaly`)**: Compares 7 syllabus classifiers (`LogisticRegression`, `DecisionTreePruned`, `GaussianNB`, `KNeighborsClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`) + unsupervised `IsolationForest` (`member2_classifier.joblib`, `member2_anomaly.joblib`).
  - **Member 3 (`Clustering + Apriori`)**: Compares `KMeans`, `AgglomerativeClustering`, `DBSCAN`, and `Apriori` without `Potability` (`member3_clusterer.joblib`, `cluster_profiles.json`).
  - **Member 4 (`Integrated FastAPI + React App`)**: Unified API, XAI, SQLite reports, Digital Twin, What-If Lab, Dataset Intelligence, and MLOps dashboard.

## 3. Mandatory Screening Disclaimer
> JalRakshak AI is a machine learning-based water-quality screening prototype. Its predictions are not official drinking-water certification. Laboratory testing and applicable regulatory standards are required to establish water safety.
