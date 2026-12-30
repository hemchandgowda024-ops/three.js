"""Modular ML orchestration service for JalRakshak AI FastAPI backend.

Loads persisted regression, classification, anomaly detection, and clustering artifacts once at
startup without retraining, handles missing artifacts gracefully, and provides dataset
analytics, XAI sensitivity explanations, what-if simulations, and batch drift checks.
"""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.database import save_analysis
from backend.explainer import (
    build_reference_dna_profiles,
    compute_sample_dna,
    evaluate_lab_priority,
    explain_single_prediction,
)
from backend.ml.concept_learning import compute_concept_learning_demo
from backend.ml.syllabus_catalog import build_syllabus_matrix
from src.config import (
    CLEANED_DATA_PATH,
    CLUSTER_PROFILES_PATH,
    DATA_TYPES_CATALOG,
    DISCLAIMER_TEXT,
    FEATURE_NAMES,
    FEATURE_SPECS,
    MEMBER1_MODEL_PATH,
    MEMBER2_ANOMALY_PATH,
    MEMBER2_CLF_PATH,
    MEMBER3_CLUSTER_PATH,
    METRICS_DIR,
    MLOPS_REGISTRY_PATH,
    MODELS_DIR,
    PLOTS_DIR,
    RAW_DATA_PATH,
    SCHEMA_SUMMARY_PATH,
    TARGET_CLASS,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, manhattan_distances
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.inference import explain_clf_vs_anomaly, validate_sample
from src.mlops import append_monitoring_event, compute_batch_drift


def _safe_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy objects into strict JSON-serializable Python values."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    return str(obj)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_model_path(primary: Path) -> Path:
    models_copy = MODELS_DIR / primary.name
    return models_copy if models_copy.exists() else primary


class JalRakshakService:
    """Stateful singleton managing loaded ML pipelines and cached historical dataset statistics."""

    def __init__(self) -> None:
        self.regressor: Any = None
        self.classifier: Any = None
        self.consensus_classifiers: dict[str, Any] = {}
        self.anomaly_detector: Any = None
        self.clusterer: Any = None
        self.availability: dict[str, dict[str, Any]] = {}

        self.schema_summary: dict[str, Any] = {}
        self.member1_metrics: dict[str, Any] = {}
        self.member2_metrics: dict[str, Any] = {}
        self.member3_metrics: dict[str, Any] = {}
        self.cluster_profiles: dict[str, Any] = {}
        self.mlops_registry: dict[str, Any] = {}
        self.reference_dna: dict[str, Any] = {}
        self.raw_df: pd.DataFrame = pd.DataFrame()
        self.train_df: pd.DataFrame = pd.DataFrame()
        self.test_df: pd.DataFrame = pd.DataFrame()
        self._dataset_intelligence_cache: dict[str, Any] | None = None
        self._concept_learning_cache: dict[str, Any] | None = None
        self._anomaly_3d_cache: dict[str, Any] | None = None
        self._clustering_3d_cache: dict[float, dict[str, Any]] = {}

    def load_all(self) -> None:
        """Load datasets, metrics metadata, and trained .joblib artifacts gracefully."""
        self.schema_summary = _read_json(SCHEMA_SUMMARY_PATH)
        self.member1_metrics = _read_json(METRICS_DIR / "member1_metrics.json")
        self.member2_metrics = _read_json(METRICS_DIR / "member2_metrics.json")
        self.member3_metrics = _read_json(METRICS_DIR / "member3_metrics.json")
        self.cluster_profiles = _read_json(CLUSTER_PROFILES_PATH)
        self.mlops_registry = _read_json(MLOPS_REGISTRY_PATH)

        if RAW_DATA_PATH.exists():
            raw = pd.read_csv(RAW_DATA_PATH)
            raw.insert(0, "sample_id", raw.index)
            self.raw_df = raw
        if TRAIN_DATA_PATH.exists():
            self.train_df = pd.read_csv(TRAIN_DATA_PATH)
        if TEST_DATA_PATH.exists():
            self.test_df = pd.read_csv(TEST_DATA_PATH)

        if not self.train_df.empty and self.schema_summary:
            self.reference_dna = build_reference_dna_profiles(
                self.train_df, self.schema_summary, self.cluster_profiles
            )

        specs = {
            "regression": ("regressor", _resolve_model_path(MEMBER1_MODEL_PATH), "Member 1 - pH Regressor"),
            "classification": ("classifier", _resolve_model_path(MEMBER2_CLF_PATH), "Member 2 - Potability Classifier"),
            "anomaly": ("anomaly_detector", _resolve_model_path(MEMBER2_ANOMALY_PATH), "Member 2 - Isolation Forest"),
            "clustering": ("clusterer", _resolve_model_path(MEMBER3_CLUSTER_PATH), "Member 3 - K-Means Clusterer"),
        }
        for comp_key, (attr_name, path, label) in specs.items():
            try:
                if not path.exists():
                    raise FileNotFoundError(f"Artifact not found at {path}")
                setattr(self, attr_name, joblib.load(path))
                self.availability[comp_key] = {"available": True, "label": label, "path": str(path), "message": "Loaded"}
            except Exception as exc:
                setattr(self, attr_name, None)
                self.availability[comp_key] = {"available": False, "label": label, "path": str(path), "message": f"Component unavailable: {exc}"}

        self._dataset_intelligence_cache = None
        self._concept_learning_cache = None
        self._anomaly_3d_cache = None
        self._clustering_3d_cache = {}

        consensus_path = _resolve_model_path(MEMBER2_CLF_PATH.parent / "member2_consensus_clfs.joblib")
        if consensus_path.exists():
            try:
                self.consensus_classifiers = joblib.load(consensus_path)
            except Exception:
                self.consensus_classifiers = {}
        else:
            self.consensus_classifiers = {}

    @property
    def model_version(self) -> str:
        return self.mlops_registry.get("environment", {}).get("model_version", "1.1.0-bciml503")

    def get_presets(self) -> dict[str, dict[str, Any]]:
        """Build real representative & unseen dataset samples for analyzer and simulator presets."""
        presets: dict[str, dict[str, Any]] = {}
        if not self.test_df.empty:
            m2_anom = self.member2_metrics.get("anomaly_detection", {}).get("disagreement_examples", {})
            pot_anom = m2_anom.get("potable_but_anomalous_sample_ids", [])
            if pot_anom:
                row = self.test_df[self.test_df["sample_id"] == pot_anom[0]].iloc[0]
                presets[f"Unseen Test #{int(row['sample_id'])} (Disagreement: Potable + Anomaly)"] = {
                    f: (None if pd.isna(row[f]) else round(float(row[f]), 3)) for f in FEATURE_NAMES
                }

            nonpot_norm = m2_anom.get("not_potable_but_statistically_normal_sample_ids", [])
            if nonpot_norm:
                row = self.test_df[self.test_df["sample_id"] == nonpot_norm[0]].iloc[0]
                presets[f"Unseen Test #{int(row['sample_id'])} (Disagreement: Flagged + Normal)"] = {
                    f: (None if pd.isna(row[f]) else round(float(row[f]), 3)) for f in FEATURE_NAMES
                }

            pot_rows = self.test_df[(self.test_df[TARGET_CLASS] == 1) & self.test_df[FEATURE_NAMES].notna().all(axis=1)]
            if not pot_rows.empty:
                row = pot_rows.iloc[0]
                presets[f"Unseen Test #{int(row['sample_id'])} (Complete Potable Record)"] = {
                    f: round(float(row[f]), 3) for f in FEATURE_NAMES
                }

            nonpot_anom = self.test_df[(self.test_df[TARGET_CLASS] == 0) & self.test_df[FEATURE_NAMES].notna().any(axis=1)]
            anom_tbl = self.member2_metrics.get("anomaly_detection", {}).get("flagged_anomalies_table", [])
            both_bad = [r["sample_id"] for r in anom_tbl if r["predicted_class"] == 0]
            if both_bad:
                row = self.test_df[self.test_df["sample_id"] == both_bad[0]].iloc[0]
                presets[f"Unseen Test #{int(row['sample_id'])} (High Priority: Flagged + Anomaly)"] = {
                    f: (None if pd.isna(row[f]) else round(float(row[f]), 3)) for f in FEATURE_NAMES
                }

        presets["Representative Median Baseline"] = {
            f: round(float(FEATURE_SPECS[f]["default"]), 3) for f in FEATURE_NAMES
        }
        presets["Edge Case: Missing pH & Sulfate Sensors"] = {
            "ph": None,
            "Hardness": 210.0,
            "Solids": 24500.0,
            "Chloramines": 7.4,
            "Sulfate": None,
            "Conductivity": 440.0,
            "Organic_carbon": 15.1,
            "Trihalomethanes": 70.0,
            "Turbidity": 4.2,
        }
        return _safe_json(presets)

    def get_dataset_intelligence(self) -> dict[str, Any]:
        """Dynamically compute EDA, distributions, box-plot quartiles, and correlations from raw CSV."""
        if self._dataset_intelligence_cache is not None:
            return self._dataset_intelligence_cache

        df = self.raw_df
        if df.empty:
            return {"error": "Dataset CSV not found."}

        total = int(len(df))
        pot_cnt = int((df[TARGET_CLASS] == 1).sum())
        nonpot_cnt = int((df[TARGET_CLASS] == 0).sum())
        total_cells = total * len(FEATURE_NAMES)
        missing_cells = int(df[FEATURE_NAMES].isna().sum().sum())
        incomplete_rows = int((df[FEATURE_NAMES].isna().any(axis=1)).sum())

        per_feature_missing = []
        histograms: dict[str, list[dict[str, Any]]] = {}
        boxplots: list[dict[str, Any]] = []
        potability_comparison: list[dict[str, Any]] = []

        desc = df[FEATURE_NAMES].describe().T
        descriptive_stats = []

        for feat in FEATURE_NAMES:
            miss_n = int(df[feat].isna().sum())
            per_feature_missing.append({
                "feature": feat,
                "missing_count": miss_n,
                "missing_pct": round((miss_n / total) * 100.0, 2),
                "present_count": total - miss_n,
                "data_type": DATA_TYPES_CATALOG.get(feat, "Numeric"),
                "unit": FEATURE_SPECS[feat]["unit"],
            })

            s_all = df[feat].dropna()
            s_0 = df[df[TARGET_CLASS] == 0][feat].dropna()
            s_1 = df[df[TARGET_CLASS] == 1][feat].dropna()

            descriptive_stats.append({
                "feature": feat,
                "count": int(desc.loc[feat, "count"]),
                "min": round(float(desc.loc[feat, "min"]), 3),
                "q25": round(float(desc.loc[feat, "25%"]), 3),
                "median": round(float(desc.loc[feat, "50%"]), 3),
                "mean": round(float(desc.loc[feat, "mean"]), 3),
                "q75": round(float(desc.loc[feat, "75%"]), 3),
                "max": round(float(desc.loc[feat, "max"]), 3),
                "std": round(float(desc.loc[feat, "std"]), 3),
            })

            # Histogram split by class using unified edges
            _, edges = np.histogram(s_all, bins=12)
            c0, _ = np.histogram(s_0, bins=edges)
            c1, _ = np.histogram(s_1, bins=edges)
            histograms[feat] = [
                {
                    "bin": f"{edges[i]:.1f}",
                    "range": f"{edges[i]:.2f} - {edges[i+1]:.2f}",
                    "non_potable": int(c0[i]),
                    "potable": int(c1[i]),
                }
                for i in range(len(c0))
            ]

            boxplots.append({
                "feature": feat,
                "non_potable": {
                    "min": round(float(s_0.min()), 2),
                    "q25": round(float(s_0.quantile(0.25)), 2),
                    "median": round(float(s_0.median()), 2),
                    "q75": round(float(s_0.quantile(0.75)), 2),
                    "max": round(float(s_0.max()), 2),
                },
                "potable": {
                    "min": round(float(s_1.min()), 2),
                    "q25": round(float(s_1.quantile(0.25)), 2),
                    "median": round(float(s_1.median()), 2),
                    "q75": round(float(s_1.quantile(0.75)), 2),
                    "max": round(float(s_1.max()), 2),
                },
            })

            potability_comparison.append({
                "feature": feat,
                "mean_non_potable": round(float(s_0.mean()), 3),
                "median_non_potable": round(float(s_0.median()), 3),
                "mean_potable": round(float(s_1.mean()), 3),
                "median_potable": round(float(s_1.median()), 3),
            })

        corr = df[FEATURE_NAMES + [TARGET_CLASS]].corr(numeric_only=True).round(4)
        corr_matrix = {
            "columns": list(corr.columns),
            "values": [[float(corr.iloc[r, c]) for c in range(len(corr.columns))] for r in range(len(corr.index))],
        }

        anomaly_flag_cnt = self.member2_metrics.get("anomaly_detection", {}).get("train_anomalies_flagged", 0)
        anomaly_test_cnt = self.member2_metrics.get("anomaly_detection", {}).get("test_anomalies_flagged", 0)

        payload = _safe_json({
            "source_notice": "Historical public Water Potability CSV benchmark (not live field sensors or municipal feeds).",
            "shape": {"rows": total, "columns": len(FEATURE_NAMES) + 1},
            "potable_count": pot_cnt,
            "non_potable_count": nonpot_cnt,
            "potable_pct": round((pot_cnt / total) * 100.0, 2),
            "non_potable_pct": round((nonpot_cnt / total) * 100.0, 2),
            "duplicate_rows": int(df.drop(columns=["sample_id"]).duplicated().sum()),
            "missing_cells_pct": round((missing_cells / total_cells) * 100.0, 2),
            "incomplete_rows_count": incomplete_rows,
            "incomplete_rows_pct": round((incomplete_rows / total) * 100.0, 2),
            "complete_rows_count": total - incomplete_rows,
            "anomalies_flagged_total": int(anomaly_flag_cnt + anomaly_test_cnt),
            "anomalies_flagged_train": int(anomaly_flag_cnt),
            "anomalies_flagged_test": int(anomaly_test_cnt),
            "per_feature_missing": per_feature_missing,
            "descriptive_stats": descriptive_stats,
            "histograms": histograms,
            "boxplots": boxplots,
            "potability_comparison": potability_comparison,
            "correlation_matrix": corr_matrix,
            "preprocessing_summary": {
                "before": f"{total} raw records in 16 block-ordered Potability runs; {incomplete_rows} rows ({round((incomplete_rows/total)*100, 1)}%) contain NaN values; Solids spans 320.9-61,227.2 vs Turbidity 1.45-6.74.",
                "after": f"Shuffled stratified 80/20 split ({len(self.train_df)} train / {len(self.test_df)} test); train-only median imputation (+ missing indicators) and RobustScaler/MinMaxScaler/StandardScaler inside scikit-learn Pipelines; zero data leakage.",
            },
            "feature_specs": FEATURE_SPECS,
            "data_types": DATA_TYPES_CATALOG,
            "similarity_audit": self.schema_summary.get("similarity_and_scaling_audit", {}),
            "feature_selection_ranking": self.schema_summary.get("feature_selection_ranking", []),
            "train_feature_stats": self.schema_summary.get("train_feature_stats", {}),
        })
        self._dataset_intelligence_cache = payload
        return payload

    def filter_dataset_records(
        self,
        potability: str = "all",
        missing_only: bool = False,
        sort_by: str = "sample_id",
        sort_dir: str = "asc",
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return filtered, sorted, paginated slice of historical water_potability records."""
        df = self.raw_df.copy()
        if df.empty:
            return {"total": 0, "rows": []}

        if potability in ("0", "1"):
            df = df[df[TARGET_CLASS] == int(potability)]
        if missing_only:
            df = df[df[FEATURE_NAMES].isna().any(axis=1)]

        valid_cols = ["sample_id"] + FEATURE_NAMES + [TARGET_CLASS]
        sort_col = sort_by if sort_by in valid_cols else "sample_id"
        df = df.sort_values(sort_col, ascending=(sort_dir.lower() != "desc"), na_position="last")

        total_filtered = int(len(df))
        page_df = df.iloc[offset : offset + limit]
        return _safe_json({
            "total": total_filtered,
            "limit": limit,
            "offset": offset,
            "rows": page_df.to_dict(orient="records"),
        })

    def predict_regression_only(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Run Member 1 pH prediction alone from the other 8 physicochemical measurements."""
        if not self.availability.get("regression", {}).get("available"):
            return {"available": False, "message": self.availability["regression"]["message"], "disclaimer": DISCLAIMER_TEXT}

        # Exclude ph from minimum count validation only if user omitted ph intentionally
        sample_for_val = dict(sample)
        sample_for_val["ph"] = None
        cleaned, errors, warnings = validate_sample(sample_for_val, self.schema_summary)
        # Allow regression when >= 5 of the 8 predictors are given
        non_null_predictors = sum(1 for f in self.member1_metrics["input_features"] if not math.isnan(cleaned.get(f, float("nan"))))
        if non_null_predictors < 5:
            return {"available": True, "valid": False, "errors": errors or ["Provide at least 5 predictor measurements."], "disclaimer": DISCLAIMER_TEXT}
        hard_errors = [e for e in errors if "At least" not in e]
        if hard_errors:
            return {"available": True, "valid": False, "errors": hard_errors, "disclaimer": DISCLAIMER_TEXT}

        reg_target = self.member1_metrics["target_feature"]
        reg_inputs = self.member1_metrics["input_features"]
        row_reg = pd.DataFrame([[cleaned[f] for f in reg_inputs]], columns=reg_inputs)
        pred_val = float(self.regressor.predict(row_reg)[0])

        measured_raw = sample.get(reg_target)
        measured_val = None if measured_raw is None or (isinstance(measured_raw, float) and math.isnan(measured_raw)) else float(measured_raw)
        return _safe_json({
            "available": True,
            "valid": True,
            "warnings": warnings,
            "target": reg_target,
            "predicted_value": pred_val,
            "measured_value": measured_val,
            "measured_minus_predicted": None if measured_val is None else (measured_val - pred_val),
            "model_name": self.member1_metrics["selected_model"],
            "model_r2_caveat": self.member1_metrics["interpretation_note"],
            "disclaimer": DISCLAIMER_TEXT,
        })

    def predict_potability_only(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Run Member 2 classification independently with graceful unavailability handling."""
        if not self.availability.get("classification", {}).get("available"):
            return {"available": False, "message": self.availability["classification"]["message"], "disclaimer": DISCLAIMER_TEXT}

        cleaned, errors, warnings = validate_sample(sample, self.schema_summary)
        if errors:
            return {"available": True, "valid": False, "errors": errors, "warnings": warnings, "disclaimer": DISCLAIMER_TEXT}

        row_9 = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
        threshold = float(self.member2_metrics.get("decision_threshold", 0.50))
        prob = float(self.classifier.predict_proba(row_9)[0, 1])
        pred = int(prob >= threshold)
        return _safe_json({
            "available": True,
            "valid": True,
            "warnings": warnings,
            "predicted_label": pred,
            "label_text": "Potable Pattern (1)" if pred == 1 else "Not Potable / Flagged (0)",
            "potable_probability": prob,
            "threshold_used": threshold,
            "model_name": self.member2_metrics["selected_classifier"],
            "disclaimer": DISCLAIMER_TEXT,
        })

    def predict_anomaly_only(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Run Member 2 Isolation Forest anomaly detection independently."""
        if not self.availability.get("anomaly", {}).get("available"):
            return {"available": False, "message": self.availability["anomaly"]["message"], "disclaimer": DISCLAIMER_TEXT}

        cleaned, errors, warnings = validate_sample(sample, self.schema_summary)
        if errors:
            return {"available": True, "valid": False, "errors": errors, "warnings": warnings, "disclaimer": DISCLAIMER_TEXT}

        row_9 = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
        raw_flag = int(self.anomaly_detector.predict(row_9)[0])
        score = float(self.anomaly_detector.decision_function(row_9)[0])
        dna = compute_sample_dna(cleaned, self.schema_summary)
        return _safe_json({
            "available": True,
            "valid": True,
            "warnings": warnings,
            "is_anomaly": raw_flag == -1,
            "flag_text": "Statistical Anomaly" if raw_flag == -1 else "Normal Distribution Range",
            "decision_score": score,
            "parameter_deviations": dna,
            "disclaimer": DISCLAIMER_TEXT,
        })

    def predict_cluster_only(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Run Member 3 K-Means cluster assignment independently."""
        if not self.availability.get("clustering", {}).get("available"):
            return {"available": False, "message": self.availability["clustering"]["message"], "disclaimer": DISCLAIMER_TEXT}

        cleaned, errors, warnings = validate_sample(sample, self.schema_summary)
        if errors:
            return {"available": True, "valid": False, "errors": errors, "warnings": warnings, "disclaimer": DISCLAIMER_TEXT}

        row_9 = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
        cid = int(self.clusterer.predict(row_9)[0])
        profile = self.cluster_profiles.get(str(cid), {})
        return _safe_json({
            "available": True,
            "valid": True,
            "warnings": warnings,
            "cluster_id": cid,
            "profile_name": profile.get("profile_name", f"Cluster {cid}"),
            "key_traits": profile.get("key_chemical_traits", []),
            "feature_medians": profile.get("feature_medians", {}),
            "labeling_note": profile.get("labeling_note", ""),
            "disclaimer": DISCLAIMER_TEXT,
        })

    def get_concept_learning(self) -> dict[str, Any]:
        """Return cached Module 2 Find-S & Candidate Elimination trace from real training data."""
        if self._concept_learning_cache is None:
            self._concept_learning_cache = _safe_json(compute_concept_learning_demo(self.train_df))
        return self._concept_learning_cache

    def get_syllabus_coverage(self) -> list[dict[str, Any]]:
        """Return live BCIML503 Modules 1-5 academic coverage table."""
        return _safe_json(
            build_syllabus_matrix(
                self.schema_summary,
                self.member1_metrics,
                self.member2_metrics,
                self.member3_metrics,
                self.mlops_registry,
            )
        )

    def compute_similarity_neighbors(self, sample: dict[str, Any], top_k: int = 6) -> dict[str, Any]:
        """Compute Euclidean, Manhattan, and Cosine similarity against historical training samples."""
        if self.train_df.empty:
            return {"valid": False, "errors": ["Training split unavailable."]}

        cleaned, errors, warnings = validate_sample(sample, self.schema_summary)
        if errors:
            return _safe_json({"valid": False, "errors": errors, "warnings": warnings, "disclaimer": DISCLAIMER_TEXT})

        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_tr_imp = imp.fit_transform(self.train_df[FEATURE_NAMES])
        X_tr_sc = scaler.fit_transform(X_tr_imp)

        q_df = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
        q_imp = imp.transform(q_df)
        q_sc = scaler.transform(q_imp)

        euc_sc = euclidean_distances(q_sc, X_tr_sc)[0]
        man_sc = manhattan_distances(q_sc, X_tr_sc)[0]
        cos_sc = cosine_similarity(q_sc, X_tr_sc)[0]
        euc_raw = euclidean_distances(q_imp, X_tr_imp)[0]

        nearest_idx = np.argsort(euc_sc)[:top_k]
        neighbors = []
        for idx in nearest_idx:
            row = self.train_df.iloc[int(idx)]
            neighbors.append({
                "sample_id": int(row["sample_id"]),
                "potability": int(row[TARGET_CLASS]),
                "scaled_euclidean_dist": round(float(euc_sc[idx]), 4),
                "scaled_manhattan_dist": round(float(man_sc[idx]), 4),
                "cosine_similarity": round(float(cos_sc[idx]), 4),
                "raw_euclidean_dist": round(float(euc_raw[idx]), 2),
                "features": {f: (None if pd.isna(row[f]) else round(float(row[f]), 3)) for f in FEATURE_NAMES},
            })

        return _safe_json({
            "valid": True,
            "warnings": warnings,
            "neighbors": neighbors,
            "scaling_note": (
                "Distances compare median-imputed vectors standardized with StandardScaler; raw Euclidean distance "
                "is dominated by Solids magnitude (up to ~61,227)."
            ),
            "disclaimer": DISCLAIMER_TEXT,
        })

    def predict_consensus(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Run all available trained Member 2 classifiers on the same water sample to show consensus/disagreement."""
        cleaned, errors, warnings = validate_sample(sample, self.schema_summary)
        if errors:
            return _safe_json({"valid": False, "errors": errors, "warnings": warnings, "disclaimer": DISCLAIMER_TEXT})
        if not self.consensus_classifiers:
            return _safe_json({"available": False, "valid": True, "models": [], "message": "Consensus classifier bundle not loaded."})

        row_9 = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
        threshold = float(self.member2_metrics.get("decision_threshold", 0.50))
        model_rows = []
        for model_name, clf in self.consensus_classifiers.items():
            prob = float(clf.predict_proba(row_9)[0, 1])
            pred = int(prob >= threshold)
            model_rows.append({
                "model": model_name,
                "predicted_label": pred,
                "label_text": "Potable Pattern (1)" if pred == 1 else "Not Potable (0)",
                "potable_probability": round(prob, 4),
                "confidence_margin": round(abs(prob - threshold), 4),
            })

        pot_votes = sum(1 for m in model_rows if m["predicted_label"] == 1)
        nonpot_votes = len(model_rows) - pot_votes
        majority = 1 if pot_votes >= nonpot_votes else 0
        agreement_pct = round((max(pot_votes, nonpot_votes) / max(len(model_rows), 1)) * 100.0, 1)

        return _safe_json({
            "available": True,
            "valid": True,
            "warnings": warnings,
            "threshold_used": threshold,
            "models": model_rows,
            "potable_votes": pot_votes,
            "non_potable_votes": nonpot_votes,
            "majority_label": majority,
            "agreement_pct": agreement_pct,
            "unanimous": pot_votes == 0 or nonpot_votes == 0,
            "limitation_note": "Ensemble classifier consensus measures model agreement on statistical patterns and does NOT establish biological drinking-water safety.",
            "disclaimer": DISCLAIMER_TEXT,
        })

    def analyze_sample(
        self,
        sample: dict[str, Any],
        save_to_history: bool = True,
        source_tag: str = "water_sample_analyzer",
        include_heavy: bool = True,
    ) -> dict[str, Any]:
        """Run unified M1-M3 prediction, XAI explanation, Water DNA, Priority rules & SQLite logging."""
        cleaned, errors, warnings = validate_sample(sample, self.schema_summary)
        if errors:
            return _safe_json({
                "valid": False,
                "errors": errors,
                "warnings": warnings,
                "disclaimer": DISCLAIMER_TEXT,
            })

        row_9 = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
        missing_count = sum(1 for f in FEATURE_NAMES if math.isnan(cleaned[f]))
        extrapolation_count = sum("outside observed training range" in w for w in warnings)

        # Member 1 Regression
        reg_out: dict[str, Any] = {"available": False, "message": self.availability["regression"]["message"]}
        ph_residual = None
        if self.regressor is not None:
            reg_target = self.member1_metrics["target_feature"]
            reg_inputs = self.member1_metrics["input_features"]
            reg_pred = float(self.regressor.predict(row_9[reg_inputs])[0])
            measured_t = cleaned.get(reg_target)
            measured_val = None if measured_t is None or math.isnan(measured_t) else float(measured_t)
            if measured_val is not None:
                ph_residual = measured_val - reg_pred
            reg_out = {
                "available": True,
                "target": reg_target,
                "predicted_value": reg_pred,
                "measured_value": measured_val,
                "measured_minus_predicted": ph_residual,
                "model_name": self.member1_metrics["selected_model"],
            }

        # Member 2 Classifier
        clf_out: dict[str, Any] = {"available": False, "message": self.availability["classification"]["message"]}
        pred_potable = None
        potable_prob = None
        if self.classifier is not None:
            threshold = float(self.member2_metrics.get("decision_threshold", 0.50))
            potable_prob = float(self.classifier.predict_proba(row_9)[0, 1])
            pred_potable = int(potable_prob >= threshold)
            clf_out = {
                "available": True,
                "predicted_label": pred_potable,
                "label_text": "Potable Pattern (1)" if pred_potable == 1 else "Not Potable / Flagged (0)",
                "potable_probability": potable_prob,
                "threshold_used": threshold,
                "model_name": self.member2_metrics["selected_classifier"],
            }

        # Member 2 Anomaly Detector
        anom_out: dict[str, Any] = {"available": False, "message": self.availability["anomaly"]["message"]}
        is_anomaly = None
        if self.anomaly_detector is not None:
            raw_anom = int(self.anomaly_detector.predict(row_9)[0])
            anom_score = float(self.anomaly_detector.decision_function(row_9)[0])
            is_anomaly = raw_anom == -1
            if pred_potable is not None:
                ag_label, ag_detail = explain_clf_vs_anomaly(pred_potable, is_anomaly)
            else:
                ag_label = "Anomaly Only"
                ag_detail = "Classifier component unavailable; anomaly score computed standalone."
            anom_out = {
                "available": True,
                "is_anomaly": is_anomaly,
                "flag_text": "Statistical Anomaly" if is_anomaly else "Normal Distribution Range",
                "decision_score": anom_score,
                "agreement_label": ag_label,
                "agreement_detail": ag_detail,
            }

        # Member 3 Clustering
        clust_out: dict[str, Any] = {"available": False, "message": self.availability["clustering"]["message"]}
        if self.clusterer is not None:
            cid = int(self.clusterer.predict(row_9)[0])
            profile = self.cluster_profiles.get(str(cid), {})
            clust_out = {
                "available": True,
                "cluster_id": cid,
                "profile_name": profile.get("profile_name", f"Cluster {cid}"),
                "key_traits": profile.get("key_chemical_traits", []),
                "feature_medians": profile.get("feature_medians", {}),
                "labeling_note": profile.get("labeling_note", ""),
            }

        # Explainable AI + Water DNA + Consensus + Laboratory Priority Rules
        dna = compute_sample_dna(cleaned, self.schema_summary)
        xai = explain_single_prediction(
            classifier=self.classifier,
            cleaned_input=cleaned,
            schema_summary=self.schema_summary,
            base_prob=potable_prob if potable_prob is not None else 0.5,
            global_importance=self.member2_metrics.get("global_feature_importance", {}),
            compute_shap=include_heavy,
        )
        consensus = self.predict_consensus(cleaned) if include_heavy and self.consensus_classifiers else {"available": False, "models": []}
        priority = evaluate_lab_priority(
            pred_potable=pred_potable,
            potable_prob=potable_prob,
            is_anomaly=is_anomaly,
            missing_count=missing_count,
            extrapolation_count=extrapolation_count,
            ph_residual=ph_residual,
        )

        sample_uid = f"JR-{uuid.uuid4().hex[:8].upper()}"
        payload = _safe_json({
            "valid": True,
            "sample_uid": sample_uid,
            "model_version": self.model_version,
            "errors": [],
            "warnings": warnings,
            "data_completeness": {
                "provided_count": len(FEATURE_NAMES) - missing_count,
                "total_count": len(FEATURE_NAMES),
                "missing_count": missing_count,
                "completeness_pct": round(((len(FEATURE_NAMES) - missing_count) / len(FEATURE_NAMES)) * 100.0, 1),
            },
            "cleaned_input": cleaned,
            "regression": reg_out,
            "classification": clf_out,
            "anomaly": anom_out,
            "clustering": clust_out,
            "consensus": consensus,
            "water_dna": dna,
            "explainable_ai": xai,
            "laboratory_priority": priority,
            "disclaimer": DISCLAIMER_TEXT,
        })

        if save_to_history:
            saved_meta = save_analysis(sample_uid, source_tag, payload)
            payload["created_at_utc"] = saved_meta["created_at_utc"]

        return payload

    def run_what_if(self, baseline: dict[str, Any], modified: dict[str, Any], sweep_feature: str = "ph") -> dict[str, Any]:
        """Run side-by-side hypothetical simulation and 1D sensitivity curve for What-If Lab."""
        base_out = self.analyze_sample(baseline, save_to_history=False, source_tag="what_if_baseline")
        mod_out = self.analyze_sample(modified, save_to_history=False, source_tag="what_if_modified")
        if not base_out["valid"] or not mod_out["valid"]:
            return _safe_json({
                "valid": False,
                "baseline_errors": base_out.get("errors", []),
                "modified_errors": mod_out.get("errors", []),
                "disclaimer": DISCLAIMER_TEXT,
            })

        feat = sweep_feature if sweep_feature in FEATURE_NAMES else "ph"
        st = self.schema_summary["train_feature_stats"][feat]
        sweep_vals = np.linspace(st["min"], st["max"], 15)
        mod_clean = mod_out["cleaned_input"]
        threshold = float(self.member2_metrics.get("decision_threshold", 0.50))

        sensitivity_curve = []
        for sv in sweep_vals:
            row_dict = {f: mod_clean[f] for f in FEATURE_NAMES}
            row_dict[feat] = float(sv)
            df_row = pd.DataFrame([[row_dict[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
            p_prob = float(self.classifier.predict_proba(df_row)[0, 1]) if self.classifier is not None else None
            a_score = float(self.anomaly_detector.decision_function(df_row)[0]) if self.anomaly_detector is not None else None
            c_id = int(self.clusterer.predict(df_row)[0]) if self.clusterer is not None else None
            sensitivity_curve.append({
                "value": round(float(sv), 3),
                "potable_probability": round(p_prob, 4) if p_prob is not None else None,
                "anomaly_score": round(a_score, 4) if a_score is not None else None,
                "cluster_id": c_id,
            })

        base_p = base_out["classification"].get("potable_probability")
        mod_p = mod_out["classification"].get("potable_probability")
        base_a = base_out["anomaly"].get("decision_score")
        mod_a = mod_out["anomaly"].get("decision_score")

        return _safe_json({
            "valid": True,
            "hypothetical_notice": (
                "HYPOTHETICAL MODEL SIMULATION ONLY. Adjusting a parameter in the model does not imply "
                "physical water treatment makes water safe to drink without certified laboratory testing."
            ),
            "baseline": base_out,
            "modified": mod_out,
            "deltas": {
                "potable_probability_delta": round(mod_p - base_p, 4) if (base_p is not None and mod_p is not None) else None,
                "anomaly_score_delta": round(mod_a - base_a, 4) if (base_a is not None and mod_a is not None) else None,
                "cluster_changed": base_out["clustering"].get("cluster_id") != mod_out["clustering"].get("cluster_id"),
                "priority_changed": base_out["laboratory_priority"].get("level") != mod_out["laboratory_priority"].get("level"),
            },
            "sweep_feature": feat,
            "threshold_used": threshold,
            "sensitivity_curve": sensitivity_curve,
            "disclaimer": DISCLAIMER_TEXT,
        })

    def screen_batch_df(self, df_in: pd.DataFrame, source: str = "batch_csv", record_telemetry: bool = True) -> dict[str, Any]:
        """Validate and analyze multiple rows using trained M1-M3 pipelines and compute drift."""
        missing_cols = [c for c in FEATURE_NAMES if c not in df_in.columns]
        if missing_cols:
            raise ValueError(f"Uploaded CSV is missing required feature columns: {missing_cols}")

        results = []
        for idx, row in df_in.iterrows():
            sample_dict = {f: row.get(f, np.nan) for f in FEATURE_NAMES}
            out = self.analyze_sample(sample_dict, save_to_history=False, source_tag=source, include_heavy=False)
            if not out["valid"]:
                results.append({
                    "row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
                    "status": "INVALID",
                    "errors": "; ".join(out["errors"]),
                    "priority_level": "Input Validation Failed",
                    "predicted_class": None,
                    "potable_probability": None,
                    "anomaly_flag": None,
                    "anomaly_score": None,
                    "cluster_id": None,
                    "cluster_profile": None,
                    "estimated_ph": None,
                })
                continue

            results.append({
                "row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
                "status": "WARNING" if out["warnings"] else "OK",
                "warnings_count": len(out["warnings"]),
                "priority_level": out["laboratory_priority"]["level"],
                "predicted_class": out["classification"].get("label_text"),
                "potable_probability": round(out["classification"]["potable_probability"], 4) if out["classification"].get("available") else None,
                "anomaly_flag": out["anomaly"].get("flag_text"),
                "anomaly_score": round(out["anomaly"]["decision_score"], 4) if out["anomaly"].get("available") else None,
                "clf_vs_anomaly": out["anomaly"].get("agreement_label"),
                "cluster_id": out["clustering"].get("cluster_id"),
                "cluster_profile": out["clustering"].get("profile_name"),
                "estimated_ph": round(out["regression"]["predicted_value"], 3) if out["regression"].get("available") else None,
            })

        res_df = pd.DataFrame(results)
        drift_report = compute_batch_drift(df_in, self.schema_summary)

        summary = {
            "total_processed": int(len(res_df)),
            "valid_rows": int((res_df["status"] != "INVALID").sum()),
            "invalid_rows": int((res_df["status"] == "INVALID").sum()),
            "predicted_potable_count": int((res_df["predicted_class"] == "Potable Pattern (1)").sum()),
            "predicted_non_potable_count": int((res_df["predicted_class"] == "Not Potable / Flagged (0)").sum()),
            "anomaly_count": int((res_df["anomaly_flag"] == "Statistical Anomaly").sum()),
            "high_priority_count": int((res_df["priority_level"] == "High review priority").sum()),
            "further_review_count": int((res_df["priority_level"] == "Further review recommended").sum()),
            "routine_review_count": int((res_df["priority_level"] == "Routine review").sum()),
            "cluster_distribution": {
                f"Cluster {int(k)}": int(v)
                for k, v in res_df["cluster_id"].dropna().value_counts().sort_index().items()
            },
        }

        if record_telemetry:
            append_monitoring_event({"source": source, **summary, "drift_status": drift_report["overall_status"]})

        return _safe_json({
            "summary": summary,
            "drift_report": drift_report,
            "results": results,
            "disclaimer": DISCLAIMER_TEXT,
        })

    def compute_regression_surface(
        self,
        feature_x: str = "Hardness",
        feature_y: str = "Solids",
        baseline: dict[str, Any] | None = None,
        grid_size: int = 16,
    ) -> dict[str, Any]:
        """Evaluate loaded Member 1 regressor over a 2D feature grid while holding remaining features fixed."""
        if not self.availability.get("regression", {}).get("available"):
            return _safe_json({"available": False, "message": self.availability["regression"]["message"]})

        reg_inputs = self.member1_metrics.get("input_features", [f for f in FEATURE_NAMES if f != "ph"])
        fx = feature_x if feature_x in reg_inputs else reg_inputs[0]
        fy = feature_y if (feature_y in reg_inputs and feature_y != fx) else next(f for f in reg_inputs if f != fx)

        stats = self.schema_summary.get("train_feature_stats", {})
        base_vals: dict[str, float] = {}
        for feat in reg_inputs:
            raw_v = (baseline or {}).get(feat)
            if raw_v is not None and not (isinstance(raw_v, float) and math.isnan(raw_v)):
                try:
                    base_vals[feat] = float(raw_v)
                    continue
                except (TypeError, ValueError):
                    pass
            base_vals[feat] = float(stats.get(feat, {}).get("median", FEATURE_SPECS[feat]["default"]))

        x_min, x_max = float(stats[fx]["min"]), float(stats[fx]["max"])
        y_min, y_max = float(stats[fy]["min"]), float(stats[fy]["max"])
        xs = np.linspace(x_min, x_max, grid_size)
        ys = np.linspace(y_min, y_max, grid_size)

        grid_rows = []
        for xv in xs:
            for yv in ys:
                row = dict(base_vals)
                row[fx] = float(xv)
                row[fy] = float(yv)
                grid_rows.append([row[f] for f in reg_inputs])

        grid_df = pd.DataFrame(grid_rows, columns=reg_inputs)
        z_preds = self.regressor.predict(grid_df)
        z_matrix = z_preds.reshape(grid_size, grid_size)

        # Actual non-null test samples for 3D residual overlay
        test_sub = self.test_df.dropna(subset=["ph"]).copy()
        test_points = []
        if not test_sub.empty:
            t_preds = self.regressor.predict(test_sub[reg_inputs])
            step = max(1, len(test_sub) // 180)
            for i in range(0, len(test_sub), step):
                row = test_sub.iloc[i]
                xv = row[fx] if not pd.isna(row[fx]) else base_vals[fx]
                yv = row[fy] if not pd.isna(row[fy]) else base_vals[fy]
                actual_ph = float(row["ph"])
                pred_ph = float(t_preds[i])
                test_points.append({
                    "sample_id": int(row["sample_id"]),
                    "x": round(float(xv), 3),
                    "y": round(float(yv), 3),
                    "actual_ph": round(actual_ph, 3),
                    "predicted_ph": round(pred_ph, 3),
                    "residual": round(actual_ph - pred_ph, 3),
                })

        return _safe_json({
            "available": True,
            "model_name": self.member1_metrics.get("selected_model", "RandomForestRegressor"),
            "feature_x": fx,
            "feature_y": fy,
            "x_values": [round(float(v), 3) for v in xs],
            "y_values": [round(float(v), 3) for v in ys],
            "z_matrix": [[round(float(v), 4) for v in row] for row in z_matrix],
            "z_min": round(float(np.min(z_matrix)), 4),
            "z_max": round(float(np.max(z_matrix)), 4),
            "fixed_reference_values": {k: round(v, 3) for k, v in base_vals.items() if k not in (fx, fy)},
            "test_points": test_points,
            "disclaimer": DISCLAIMER_TEXT,
        })

    def get_anomaly_3d_space(self) -> dict[str, Any]:
        """Project unseen test samples into 3D PCA statistical feature space with real Isolation Forest scores."""
        if self._anomaly_3d_cache is not None:
            return self._anomaly_3d_cache
        if self.train_df.empty or self.test_df.empty or self.anomaly_detector is None or self.classifier is None:
            return _safe_json({"available": False, "message": "Required dataset or models unavailable."})

        from sklearn.decomposition import PCA
        from sklearn.preprocessing import RobustScaler

        imp = SimpleImputer(strategy="median")
        scaler = RobustScaler()
        pca = PCA(n_components=3, random_state=42)

        X_tr = scaler.fit_transform(imp.fit_transform(self.train_df[FEATURE_NAMES]))
        pca.fit(X_tr)

        X_te_raw = self.test_df[FEATURE_NAMES]
        X_te_pca = pca.transform(scaler.transform(imp.transform(X_te_raw)))

        threshold = float(self.member2_metrics.get("decision_threshold", 0.49))
        probs = self.classifier.predict_proba(X_te_raw)[:, 1]
        preds = (probs >= threshold).astype(int)
        anom_flags = self.anomaly_detector.predict(X_te_raw)
        anom_scores = self.anomaly_detector.decision_function(X_te_raw)

        train_means = self.train_df[FEATURE_NAMES].mean()
        train_stds = self.train_df[FEATURE_NAMES].std().replace(0, 1.0)
        z_df = (X_te_raw - train_means) / train_stds

        points = []
        for i in range(len(self.test_df)):
            row = self.test_df.iloc[i]
            row_z = z_df.iloc[i].dropna()
            top_feat = str(row_z.abs().idxmax()) if not row_z.empty else FEATURE_NAMES[0]
            top_z = float(row_z[top_feat]) if top_feat in row_z else 0.0
            points.append({
                "sample_id": int(row["sample_id"]),
                "pc1": round(float(X_te_pca[i, 0]), 4),
                "pc2": round(float(X_te_pca[i, 1]), 4),
                "pc3": round(float(X_te_pca[i, 2]), 4),
                "anomaly_score": round(float(anom_scores[i]), 4),
                "is_anomaly": bool(anom_flags[i] == -1),
                "potable_prob": round(float(probs[i]), 4),
                "predicted_class": int(preds[i]),
                "true_class": int(row[TARGET_CLASS]),
                "top_deviation_feature": top_feat,
                "top_deviation_z": round(top_z, 2),
                "features": {f: (None if pd.isna(row[f]) else round(float(row[f]), 3)) for f in FEATURE_NAMES},
            })

        self._anomaly_3d_cache = _safe_json({
            "available": True,
            "space_notice": "Statistical PCA Feature Space (PC1, PC2, PC3) — not a geographical map.",
            "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "total_points": len(points),
            "anomaly_count": int(sum(1 for p in points if p["is_anomaly"])),
            "points": points,
        })
        return self._anomaly_3d_cache

    def get_clustering_3d_space(self, eps: float = 1.8) -> dict[str, Any]:
        """Return 3D PCA coordinates for K-Means clusters, centroids, and real DBSCAN labels/noise."""
        eps_key = round(float(eps), 2)
        if eps_key in self._clustering_3d_cache:
            return self._clustering_3d_cache[eps_key]
        if self.train_df.empty or self.test_df.empty or self.clusterer is None:
            return _safe_json({"available": False, "message": "Clustering pipeline unavailable."})

        from sklearn.cluster import DBSCAN
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score

        prep = self.clusterer[:-1]
        km = self.clusterer[-1]
        X_tr_sc = prep.transform(self.train_df[FEATURE_NAMES])
        X_te_sc = prep.transform(self.test_df[FEATURE_NAMES])

        pca = PCA(n_components=3, random_state=42)
        pca.fit(X_tr_sc)
        coords_te = pca.transform(X_te_sc)
        km_labels_te = km.predict(X_te_sc)
        centroids_pca = pca.transform(km.cluster_centers_)

        # Real DBSCAN on StandardScaler test/train space (matching member3_train.py)
        db_prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        X_tr_std = db_prep.fit_transform(self.train_df[FEATURE_NAMES])
        X_te_std = db_prep.transform(self.test_df[FEATURE_NAMES])
        db_model = DBSCAN(eps=eps_key, min_samples=10)
        db_labels_te = db_model.fit_predict(X_te_std)

        n_db_clusters = len(set(db_labels_te) - {-1})
        db_noise = int((db_labels_te == -1).sum())
        db_sil = None
        if n_db_clusters >= 2 and (db_labels_te != -1).sum() > n_db_clusters:
            mask = db_labels_te != -1
            db_sil = round(float(silhouette_score(X_te_std[mask], db_labels_te[mask])), 4)

        points = []
        for i in range(len(self.test_df)):
            row = self.test_df.iloc[i]
            points.append({
                "sample_id": int(row["sample_id"]),
                "pc1": round(float(coords_te[i, 0]), 4),
                "pc2": round(float(coords_te[i, 1]), 4),
                "pc3": round(float(coords_te[i, 2]), 4),
                "kmeans_cluster": int(km_labels_te[i]),
                "dbscan_cluster": int(db_labels_te[i]),
                "potable": int(row[TARGET_CLASS]),
                "features": {f: (None if pd.isna(row[f]) else round(float(row[f]), 2)) for f in FEATURE_NAMES},
            })

        centroids = [
            {
                "cluster_id": int(cid),
                "pc1": round(float(centroids_pca[cid, 0]), 4),
                "pc2": round(float(centroids_pca[cid, 1]), 4),
                "pc3": round(float(centroids_pca[cid, 2]), 4),
                "profile_name": self.cluster_profiles.get(str(cid), {}).get("profile_name", f"Cluster {cid}"),
                "traits": self.cluster_profiles.get(str(cid), {}).get("key_chemical_traits", []),
            }
            for cid in range(len(centroids_pca))
        ]

        payload = _safe_json({
            "available": True,
            "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
            "kmeans_silhouette_train": round(float(self.member3_metrics.get("train_silhouette", 0.0)), 4),
            "kmeans_silhouette_test": round(float(self.member3_metrics.get("test_silhouette", 0.0)), 4),
            "dbscan_summary": {
                "eps": eps_key,
                "min_samples": 10,
                "clusters_found": n_db_clusters,
                "noise_count": db_noise,
                "noise_pct": round((db_noise / max(len(self.test_df), 1)) * 100.0, 1),
                "silhouette_excluding_noise": db_sil,
            },
            "centroids": centroids,
            "points": points,
        })
        self._clustering_3d_cache[eps_key] = payload
        return payload

    def project_sample_to_pca(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Project a single water sample into the exact 3D PCA coordinates used by Anomaly Radar and Clustering."""
        cleaned, errors, warnings = validate_sample(sample, self.schema_summary)
        if errors:
            return _safe_json({"valid": False, "errors": errors})

        from sklearn.decomposition import PCA
        from sklearn.preprocessing import RobustScaler

        row_9 = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)

        # Anomaly PCA space (RobustScaler on train)
        imp_a = SimpleImputer(strategy="median")
        sc_a = RobustScaler()
        pca_a = PCA(n_components=3, random_state=42)
        pca_a.fit(sc_a.fit_transform(imp_a.fit_transform(self.train_df[FEATURE_NAMES])))
        anom_coords = pca_a.transform(sc_a.transform(imp_a.transform(row_9)))[0]

        # Clustering PCA space (clusterer[:-1] on train)
        clust_coords = [0.0, 0.0, 0.0]
        cid = None
        if self.clusterer is not None:
            prep = self.clusterer[:-1]
            pca_c = PCA(n_components=3, random_state=42)
            pca_c.fit(prep.transform(self.train_df[FEATURE_NAMES]))
            clust_coords = pca_c.transform(prep.transform(row_9))[0]
            cid = int(self.clusterer.predict(row_9)[0])

        anom_score = float(self.anomaly_detector.decision_function(row_9)[0]) if self.anomaly_detector else None
        is_anom = bool(int(self.anomaly_detector.predict(row_9)[0]) == -1) if self.anomaly_detector else False
        prob = float(self.classifier.predict_proba(row_9)[0, 1]) if self.classifier else None

        return _safe_json({
            "valid": True,
            "warnings": warnings,
            "anomaly_pca": {"pc1": round(float(anom_coords[0]), 4), "pc2": round(float(anom_coords[1]), 4), "pc3": round(float(anom_coords[2]), 4)},
            "clustering_pca": {"pc1": round(float(clust_coords[0]), 4), "pc2": round(float(clust_coords[1]), 4), "pc3": round(float(clust_coords[2]), 4)},
            "cluster_id": cid,
            "anomaly_score": round(anom_score, 4) if anom_score is not None else None,
            "is_anomaly": is_anom,
            "potable_prob": round(prob, 4) if prob is not None else None,
        })

    def get_apriori_network(
        self,
        min_support: float = 0.03,
        min_confidence: float = 0.50,
        min_lift: float = 1.01,
    ) -> dict[str, Any]:
        """Compute Apriori item frequencies and association rules dynamically for 3D knowledge graph."""
        if self.train_df.empty:
            return _safe_json({"available": False, "rules": [], "nodes": []})

        from src.member3_train import mine_apriori_rules

        ap = mine_apriori_rules(
            self.train_df,
            min_support=max(0.015, min(0.30, float(min_support))),
            min_confidence=max(0.25, min(0.95, float(min_confidence))),
            max_len=3,
        )
        rules = [r for r in ap.get("top_rules", []) if r["lift"] >= float(min_lift)]

        # Extract single-item frequencies for node sizing
        item_supports: dict[str, float] = {}
        for it in ap.get("top_itemsets", []):
            if it["length"] == 1:
                item_supports[it["itemset"]] = it["support"]

        # Ensure every item appearing in rules has a measured support value from train_df
        n = len(self.train_df)
        for feat in FEATURE_NAMES:
            q25, q75 = float(self.train_df[feat].quantile(0.25)), float(self.train_df[feat].quantile(0.75))
            s = self.train_df[feat]
            item_supports.setdefault(f"{feat}=Low", round(float((s <= q25).sum() / n), 4))
            item_supports.setdefault(f"{feat}=High", round(float((s >= q75).sum() / n), 4))
        item_supports.setdefault("Potability=0", round(float((self.train_df[TARGET_CLASS] == 0).sum() / n), 4))
        item_supports.setdefault("Potability=1", round(float((self.train_df[TARGET_CLASS] == 1).sum() / n), 4))

        return _safe_json({
            "available": True,
            "engine": ap["engine"],
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "frequent_itemsets_count": ap["frequent_itemsets_count"],
            "closed_itemsets_count": ap["closed_itemsets_count"],
            "rules_count": len(rules),
            "rules": rules,
            "item_supports": item_supports,
            "causality_disclaimer": (
                "Association rules indicate statistical co-occurrence across discretized dataset quartiles, "
                "not chemical causation."
            ),
        })
