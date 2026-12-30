"""Member 4 – Unified Inference & Input Validation Engine for Project JalRakshak.

Loads pre-trained scikit-learn Pipelines saved by Members 1, 2, and 3 without retraining,
enforces physical & statistical input validation, runs regression, classification, anomaly,
and clustering predictions, explains classifier-vs-anomaly disagreements, and outputs a
consolidated screening triage summary with mandatory non-certification notices.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CLUSTER_PROFILES_PATH,
    DISCLAIMER_TEXT,
    FEATURE_NAMES,
    FEATURE_SPECS,
    MEMBER1_MODEL_PATH,
    MEMBER2_ANOMALY_PATH,
    MEMBER2_CLF_PATH,
    MEMBER3_CLUSTER_PATH,
    METRICS_DIR,
    MLOPS_REGISTRY_PATH,
    SCHEMA_SUMMARY_PATH,
    TEST_DATA_PATH,
)
from src.mlops import append_monitoring_event, compute_batch_drift

MIN_NON_NULL_FEATURES = 6


@dataclass
class JalRakshakBundle:
    """Container holding all saved team artifacts and metadata."""

    regressor: Any
    classifier: Any
    anomaly_detector: Any
    clusterer: Any
    member1_metrics: dict
    member2_metrics: dict
    member3_metrics: dict
    cluster_profiles: dict
    schema_summary: dict
    mlops_registry: dict


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_bundle() -> JalRakshakBundle:
    """Load all persisted Member 1-3 pipelines and evaluation metadata."""
    required = [
        MEMBER1_MODEL_PATH,
        MEMBER2_CLF_PATH,
        MEMBER2_ANOMALY_PATH,
        MEMBER3_CLUSTER_PATH,
        CLUSTER_PROFILES_PATH,
        SCHEMA_SUMMARY_PATH,
        METRICS_DIR / "member1_metrics.json",
        METRICS_DIR / "member2_metrics.json",
        METRICS_DIR / "member3_metrics.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required model/metadata artifacts. Run training pipeline first:\n"
            + "\n".join(missing)
        )

    return JalRakshakBundle(
        regressor=joblib.load(MEMBER1_MODEL_PATH),
        classifier=joblib.load(MEMBER2_CLF_PATH),
        anomaly_detector=joblib.load(MEMBER2_ANOMALY_PATH),
        clusterer=joblib.load(MEMBER3_CLUSTER_PATH),
        member1_metrics=_read_json(METRICS_DIR / "member1_metrics.json"),
        member2_metrics=_read_json(METRICS_DIR / "member2_metrics.json"),
        member3_metrics=_read_json(METRICS_DIR / "member3_metrics.json"),
        cluster_profiles=_read_json(CLUSTER_PROFILES_PATH),
        schema_summary=_read_json(SCHEMA_SUMMARY_PATH),
        mlops_registry=_read_json(MLOPS_REGISTRY_PATH) if MLOPS_REGISTRY_PATH.exists() else {},
    )


def validate_sample(
    sample: dict[str, Any],
    schema_summary: dict,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Validate physical constraints and check training-range bounds for one water sample.

    Returns (sanitized_sample, errors, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, float] = {}
    train_stats = schema_summary.get("train_feature_stats", {})

    provided_count = 0
    for feat in FEATURE_NAMES:
        raw_val = sample.get(feat, None)
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == "") or pd.isna(raw_val):
            cleaned[feat] = float("nan")
            warnings.append(f"{feat} is missing and will be imputed with training median during screening.")
            continue

        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"{feat} must be numeric (got {raw_val!r}).")
            continue

        if math.isnan(val) or math.isinf(val):
            cleaned[feat] = float("nan")
            if math.isinf(val):
                errors.append(f"{feat} cannot be infinite.")
            continue

        spec = FEATURE_SPECS[feat]
        phys_min = spec["physical_min"]
        phys_max = spec["physical_max"]
        if phys_min is not None and val < phys_min:
            errors.append(f"{feat} = {val:.3f} violates physical lower bound (>= {phys_min}).")
            continue
        if phys_max is not None and val > phys_max:
            errors.append(f"{feat} = {val:.3f} violates physical upper bound (<= {phys_max}).")
            continue

        cleaned[feat] = val
        provided_count += 1

        if feat in train_stats:
            t_min = train_stats[feat]["min"]
            t_max = train_stats[feat]["max"]
            if val < t_min or val > t_max:
                warnings.append(
                    f"{feat} = {val:.2f} lies outside observed training range [{t_min:.2f}, {t_max:.2f}] "
                    "(model extrapolating)."
                )

    if provided_count < MIN_NON_NULL_FEATURES and not errors:
        errors.append(
            f"At least {MIN_NON_NULL_FEATURES} of {len(FEATURE_NAMES)} parameters are required "
            f"(only {provided_count} provided)."
        )

    return cleaned, errors, warnings


def explain_clf_vs_anomaly(pred_potable: int, is_anomaly: bool) -> tuple[str, str]:
    """Return agreement state and plain-language explanation of classifier vs IsolationForest."""
    if pred_potable == 1 and not is_anomaly:
        return (
            "Agree (Potable Pattern + Normal Profile)",
            "Both models align: supervised screening favors Potable (1) and physicochemical values fall within dense historical ranges.",
        )
    if pred_potable == 0 and is_anomaly:
        return (
            "Agree (Flagged + Statistical Anomaly)",
            "Both models flag this sample: supervised screening predicts Not Potable (0) and Isolation Forest marks it statistically unusual.",
        )
    if pred_potable == 1 and is_anomaly:
        return (
            "Disagree (Potable Class vs Statistical Anomaly)",
            "Disagreement explanation: the supervised classifier favors Potable (1), but Isolation Forest flags an unusual feature combination in a sparse region where classifier extrapolation is uncertain.",
        )
    return (
        "Disagree (Not Potable Class vs Normal Profile)",
        "Disagreement explanation: parameter magnitudes lie near common bulk ranges (Isolation Forest = Normal), yet supervised non-linear boundaries associate this combination with Not Potable (0) records.",
    )


def compute_triage(
    pred_potable: int,
    potable_prob: float,
    is_anomaly: bool,
    extrapolation_warnings: int,
) -> tuple[str, str, str]:
    """Synthesize M1/M2/M3 screening signals into an operational lab-testing priority tier."""
    if (pred_potable == 0 and is_anomaly) or extrapolation_warnings >= 2:
        return (
            "Priority Lab Re-Test",
            "error",
            "Elevated concern across multiple screening signals (or multiple extreme out-of-range measurements). Prioritize laboratory verification before distribution.",
        )
    if pred_potable == 0 or is_anomaly or (0.40 <= potable_prob <= 0.60):
        return (
            "Confirmatory Lab Review",
            "warning",
            "At least one screening indicator flagged potential contamination, statistical novelty, or borderline uncertainty. Recommend confirmatory lab check.",
        )
    return (
        "Routine Screening Clear",
        "success",
        "Supervised screening favors Potable (1) with non-anomalous feature combinations. Maintain routine monitoring schedule (not official certification).",
    )


def predict_sample(bundle: JalRakshakBundle, sample: dict[str, Any]) -> dict[str, Any]:
    """Validate and run complete M1 + M2 + M3 screening inference on a single sample."""
    cleaned, errors, warnings = validate_sample(sample, bundle.schema_summary)
    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "disclaimer": DISCLAIMER_TEXT,
        }

    row_9 = pd.DataFrame([[cleaned[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)

    # Member 1: Regression prediction for target parameter
    reg_target = bundle.member1_metrics["target_feature"]
    reg_inputs = bundle.member1_metrics["input_features"]
    row_reg = row_9[reg_inputs]
    reg_pred = float(bundle.regressor.predict(row_reg)[0])
    measured_target = cleaned.get(reg_target)
    reg_delta = None
    if measured_target is not None and not math.isnan(measured_target):
        reg_delta = float(measured_target - reg_pred)

    # Member 2: Classifier + Isolation Forest
    threshold = float(bundle.member2_metrics.get("decision_threshold", 0.50))
    potable_prob = float(bundle.classifier.predict_proba(row_9)[0, 1])
    pred_potable = int(potable_prob >= threshold)

    anomaly_raw = int(bundle.anomaly_detector.predict(row_9)[0])  # -1 = anomaly, 1 = normal
    anomaly_score = float(bundle.anomaly_detector.decision_function(row_9)[0])
    is_anomaly = anomaly_raw == -1
    agreement_label, agreement_detail = explain_clf_vs_anomaly(pred_potable, is_anomaly)

    # Member 3: Clustering profile
    cluster_id = int(bundle.clusterer.predict(row_9)[0])
    profile = bundle.cluster_profiles.get(str(cluster_id), {})

    extrapolation_count = sum("outside observed training range" in w for w in warnings)
    triage_level, triage_severity, triage_note = compute_triage(
        pred_potable=pred_potable,
        potable_prob=potable_prob,
        is_anomaly=is_anomaly,
        extrapolation_warnings=extrapolation_count,
    )

    return {
        "valid": True,
        "errors": [],
        "warnings": warnings,
        "cleaned_input": cleaned,
        "regression": {
            "target": reg_target,
            "predicted_value": reg_pred,
            "measured_value": None if measured_target is None or math.isnan(measured_target) else float(measured_target),
            "measured_minus_predicted": reg_delta,
            "model_name": bundle.member1_metrics["selected_model"],
        },
        "classification": {
            "predicted_label": pred_potable,
            "label_text": "Potable Pattern (1)" if pred_potable == 1 else "Not Potable / Flagged (0)",
            "potable_probability": potable_prob,
            "threshold_used": threshold,
            "model_name": bundle.member2_metrics["selected_classifier"],
        },
        "anomaly": {
            "is_anomaly": is_anomaly,
            "flag_text": "Statistical Anomaly" if is_anomaly else "Normal Distribution Range",
            "decision_score": anomaly_score,
            "agreement_label": agreement_label,
            "agreement_detail": agreement_detail,
        },
        "clustering": {
            "cluster_id": cluster_id,
            "profile_name": profile.get("profile_name", f"Cluster {cluster_id}"),
            "key_traits": profile.get("key_chemical_traits", []),
            "labeling_note": profile.get("labeling_note", ""),
        },
        "triage": {
            "level": triage_level,
            "severity": triage_severity,
            "summary": triage_note,
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


def predict_batch(bundle: JalRakshakBundle, df_input: pd.DataFrame) -> pd.DataFrame:
    """Validate and run screening inference across a DataFrame of uploaded samples."""
    records = []
    for idx, row in df_input.iterrows():
        sample_dict = {feat: row.get(feat, np.nan) for feat in FEATURE_NAMES}
        out = predict_sample(bundle, sample_dict)
        if not out["valid"]:
            records.append({
                "row_index": idx,
                "status": "INVALID",
                "errors": "; ".join(out["errors"]),
                "triage_level": "Input Validation Failed",
                "predicted_class": None,
                "potable_probability": None,
                "anomaly_flag": None,
                "anomaly_score": None,
                "cluster_profile": None,
                f"estimated_{bundle.member1_metrics['target_feature']}": None,
            })
            continue

        records.append({
            "row_index": idx,
            "status": "WARNING" if out["warnings"] else "OK",
            "warnings_count": len(out["warnings"]),
            "triage_level": out["triage"]["level"],
            "predicted_class": out["classification"]["label_text"],
            "potable_probability": round(out["classification"]["potable_probability"], 3),
            "anomaly_flag": out["anomaly"]["flag_text"],
            "anomaly_score": round(out["anomaly"]["decision_score"], 4),
            "clf_vs_anomaly": out["anomaly"]["agreement_label"],
            "cluster_profile": out["clustering"]["profile_name"],
            f"estimated_{out['regression']['target']}": round(out["regression"]["predicted_value"], 3),
        })
    return pd.DataFrame(records)


def analyze_batch_drift(bundle: JalRakshakBundle, df_input: pd.DataFrame) -> dict[str, Any]:
    """Run Module 5 batch distribution drift monitoring against training baselines."""
    return compute_batch_drift(df_input, bundle.schema_summary)


def log_screening_telemetry(source: str, summary: dict[str, Any]) -> None:
    """Record non-PII operational screening counts into MLOps monitoring log."""
    append_monitoring_event({"source": source, **summary})


def get_demo_presets(bundle: JalRakshakBundle) -> dict[str, dict[str, Any]]:
    """Build deterministic unseen test-split + edge-case presets for live demonstrations."""
    presets: dict[str, dict[str, Any]] = {}

    if TEST_DATA_PATH.exists():
        test_df = pd.read_csv(TEST_DATA_PATH)
        m2_anom = bundle.member2_metrics.get("anomaly_detection", {}).get("disagreement_examples", {})

        potable_anom_ids = m2_anom.get("potable_but_anomalous_sample_ids", [])
        if potable_anom_ids:
            row = test_df[test_df["sample_id"] == potable_anom_ids[0]].iloc[0]
            presets[f"Unseen Holdout #{int(row['sample_id'])} (Disagreement: Potable + Anomaly)"] = {
                f: (None if pd.isna(row[f]) else round(float(row[f]), 3)) for f in FEATURE_NAMES
            }

        nonpot_norm_ids = m2_anom.get("not_potable_but_statistically_normal_sample_ids", [])
        if nonpot_norm_ids:
            row = test_df[test_df["sample_id"] == nonpot_norm_ids[0]].iloc[0]
            presets[f"Unseen Holdout #{int(row['sample_id'])} (Disagreement: Flagged + Normal)"] = {
                f: (None if pd.isna(row[f]) else round(float(row[f]), 3)) for f in FEATURE_NAMES
            }

        # Pick first complete potable row from unseen holdout test set
        pot_rows = test_df[(test_df["Potability"] == 1) & test_df[FEATURE_NAMES].notna().all(axis=1)]
        if not pot_rows.empty:
            row = pot_rows.iloc[0]
            presets[f"Unseen Holdout #{int(row['sample_id'])} (Representative Complete Sample)"] = {
                f: round(float(row[f]), 3) for f in FEATURE_NAMES
            }

    # Edge cases explicitly testing validation & missing-sensor fallback
    presets["Synthetic Edge Case: Missing pH & Sulfate (Sensor Fallback)"] = {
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
    presets["Synthetic Edge Case: Extreme Solids & Low pH (Out-of-Range Warning)"] = {
        "ph": 0.5,
        "Hardness": 310.0,
        "Solids": 65000.0,
        "Chloramines": 12.5,
        "Sulfate": 470.0,
        "Conductivity": 780.0,
        "Organic_carbon": 26.0,
        "Trihalomethanes": 120.0,
        "Turbidity": 6.8,
    }
    return presets
