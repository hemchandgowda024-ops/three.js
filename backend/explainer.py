"""Explainable AI, Water DNA similarity normalization, and transparent lab priority rules."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.config import FEATURE_NAMES, TARGET_CLASS

try:
    import shap
except Exception:  # pragma: no cover
    shap = None


def _normalize_value(val: float | None, f_min: float, f_max: float) -> float:
    """Scale value to [0, 100] relative to observed training range (statistical normalization only)."""
    if val is None or math.isnan(val):
        return 50.0
    span = f_max - f_min
    if span <= 0:
        return 50.0
    pct = ((float(val) - f_min) / span) * 100.0
    return round(max(0.0, min(100.0, pct)), 2)


def build_reference_dna_profiles(
    train_df: pd.DataFrame,
    schema_summary: dict[str, Any],
    cluster_profiles: dict[str, Any],
) -> dict[str, Any]:
    """Compute normalized [0..100] benchmark profiles for 9-axis Water DNA Radar comparisons."""
    stats = schema_summary.get("train_feature_stats", {})

    def norm_vector(series_map: dict[str, float]) -> dict[str, float]:
        return {
            feat: _normalize_value(
                series_map.get(feat),
                stats[feat]["min"],
                stats[feat]["max"],
            )
            for feat in FEATURE_NAMES
        }

    med_all = train_df[FEATURE_NAMES].median().to_dict()
    med_potable = train_df[train_df[TARGET_CLASS] == 1][FEATURE_NAMES].median().to_dict()
    med_nonpot = train_df[train_df[TARGET_CLASS] == 0][FEATURE_NAMES].median().to_dict()

    clusters_norm = {}
    for cid, prof in cluster_profiles.items():
        clusters_norm[cid] = norm_vector(prof.get("feature_medians", {}))

    return {
        "normalization_note": (
            "Normalized 0-100 against observed training [min, max] bounds. Represents statistical "
            "similarity across dataset records, not regulatory drinking-water limits."
        ),
        "dataset_median": norm_vector(med_all),
        "potable_profile": norm_vector(med_potable),
        "non_potable_profile": norm_vector(med_nonpot),
        "clusters": clusters_norm,
        "raw_medians": {k: round(float(v), 3) for k, v in med_all.items()},
    }


def compute_sample_dna(
    cleaned_input: dict[str, float],
    schema_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build per-parameter Water DNA vector and Z-score deviations for a single water sample."""
    stats = schema_summary.get("train_feature_stats", {})
    dna = []
    for feat in FEATURE_NAMES:
        st = stats[feat]
        val = cleaned_input.get(feat)
        is_missing = val is None or (isinstance(val, float) and math.isnan(val))
        effective_val = st["median"] if is_missing else float(val)
        z_score = (effective_val - st["mean"]) / (st["std"] or 1.0)
        med_diff_pct = ((effective_val - st["median"]) / abs(st["median"])) * 100.0 if st["median"] else 0.0
        dna.append({
            "feature": feat,
            "raw_value": None if is_missing else round(float(val), 3),
            "imputed_value": round(effective_val, 3),
            "is_missing": is_missing,
            "normalized_0_100": _normalize_value(effective_val, st["min"], st["max"]),
            "train_median": round(float(st["median"]), 3),
            "median_diff_pct": round(float(med_diff_pct), 1),
            "z_score": round(float(z_score), 3),
            "is_tail_deviation": abs(z_score) >= 2.0,
        })
    return dna


def explain_single_prediction(
    classifier: Any,
    cleaned_input: dict[str, float],
    schema_summary: dict[str, Any],
    base_prob: float,
    global_importance: dict[str, float],
    compute_shap: bool = True,
) -> dict[str, Any]:
    """Compute local SHAP / baseline-sensitivity contributions and compare with global importance."""
    stats = schema_summary.get("train_feature_stats", {})
    base_row = {feat: (stats[feat]["median"] if math.isnan(cleaned_input[feat]) else cleaned_input[feat]) for feat in FEATURE_NAMES}

    shap_map: dict[str, float] = {}
    shap_base_value: float | None = None
    shap_engine = "Baseline Median Replacement Sensitivity"
    if compute_shap and shap is not None and classifier is not None:
        try:
            bg_df = pd.DataFrame([[stats[f]["median"] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
            row_df = pd.DataFrame([[base_row[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)

            def _predict_pos_prob(arr: Any) -> Any:
                df_in = pd.DataFrame(arr, columns=FEATURE_NAMES)
                return classifier.predict_proba(df_in)[:, 1]

            explainer = shap.PermutationExplainer(_predict_pos_prob, bg_df)
            sv = explainer(row_df, max_evals=128)
            shap_base_value = float(sv.base_values[0])
            for idx, feat in enumerate(FEATURE_NAMES):
                shap_map[feat] = round(float(sv.values[0][idx]), 4)
            shap_engine = "SHAP PermutationExplainer (median background) + global test permutation importance"
        except Exception:
            shap_map = {}

    local_contributions = []
    for feat in FEATURE_NAMES:
        val = cleaned_input.get(feat)
        is_missing = val is None or (isinstance(val, float) and math.isnan(val))
        if feat in shap_map:
            delta = shap_map[feat]
        elif is_missing or classifier is None:
            delta = 0.0
        else:
            perturbed = dict(base_row)
            perturbed[feat] = stats[feat]["median"]
            df_pert = pd.DataFrame([[perturbed[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
            prob_without = float(classifier.predict_proba(df_pert)[0, 1])
            delta = float(base_prob - prob_without)

        z_val = (base_row[feat] - stats[feat]["mean"]) / (stats[feat]["std"] or 1.0)
        local_contributions.append({
            "feature": feat,
            "measured_value": None if is_missing else round(float(val), 3),
            "train_median": round(float(stats[feat]["median"]), 3),
            "local_prob_contribution": round(delta, 4),
            "shap_value": shap_map.get(feat, round(delta, 4)),
            "direction": "toward_potable" if delta > 0.002 else ("toward_non_potable" if delta < -0.002 else "neutral"),
            "z_score": round(float(z_val), 3),
            "global_importance": round(float(global_importance.get(feat, 0.0)), 4),
        })

    local_contributions.sort(key=lambda x: abs(x["local_prob_contribution"]), reverse=True)
    return {
        "method": shap_engine,
        "shap_available": bool(shap_map),
        "shap_base_value": round(shap_base_value, 4) if shap_base_value is not None else None,
        "local_contributions": local_contributions,
        "global_importance": [
            {"feature": k, "importance": round(float(v), 4)} for k, v in global_importance.items()
        ],
        "causality_caveat": (
            "Feature attributions quantify how each measurement shifts the classifier probability relative to "
            "the training median baseline. Statistical associations do not prove physical contamination causality."
        ),
    }


def evaluate_lab_priority(
    pred_potable: int | None,
    potable_prob: float | None,
    is_anomaly: bool | None,
    missing_count: int,
    extrapolation_count: int,
    ph_residual: float | None,
) -> dict[str, Any]:
    """Rule-based laboratory testing prioritization with exact triggered rules and evidence."""
    triggered_rules: list[dict[str, str]] = []

    if pred_potable == 0:
        triggered_rules.append({
            "rule_id": "R1_NON_POTABLE_CLASS",
            "title": "Classifier predicts Non-Potable pattern (0)",
            "evidence": f"Model P(Potable=1) = {potable_prob:.1%} falls below screening cutoff.",
        })
    if is_anomaly is True:
        triggered_rules.append({
            "rule_id": "R2_STATISTICAL_ANOMALY",
            "title": "Isolation Forest flagged unusual multivariate profile",
            "evidence": "Sample falls in a sparse historical feature region (IsolationForest = Anomaly).",
        })
    if potable_prob is not None and 0.40 <= potable_prob <= 0.60:
        triggered_rules.append({
            "rule_id": "R3_BORDERLINE_UNCERTAINTY",
            "title": "Near-threshold classifier uncertainty",
            "evidence": f"Probability {potable_prob:.1%} sits inside borderline band [40%, 60%].",
        })
    if extrapolation_count >= 1:
        triggered_rules.append({
            "rule_id": "R4_OUT_OF_DISTRIBUTION",
            "title": "Parameter outside observed training range",
            "evidence": f"{extrapolation_count} parameter(s) exceed training [min, max]; extrapolation risk.",
        })
    if missing_count >= 2:
        triggered_rules.append({
            "rule_id": "R5_MISSING_SENSORS",
            "title": "Multiple missing sensor measurements imputed",
            "evidence": f"{missing_count} of 9 measurements were imputed via training medians.",
        })
    if ph_residual is not None and abs(ph_residual) >= 2.5:
        triggered_rules.append({
            "rule_id": "R6_PH_MODEL_DISCREPANCY",
            "title": "Large divergence from regression pH reference",
            "evidence": f"|Measured pH - Predicted pH| = {abs(ph_residual):.2f} >= 2.5 units.",
        })

    if (pred_potable == 0 and is_anomaly is True) or extrapolation_count >= 2 or (pred_potable == 0 and len(triggered_rules) >= 3):
        level = "High review priority"
        severity = "red"
        summary = "Multiple contamination or statistical-novelty indicators triggered. Prioritize laboratory assay immediately."
    elif pred_potable == 0 or is_anomaly is True or len(triggered_rules) >= 1:
        level = "Further review recommended"
        severity = "amber"
        summary = "At least one screening indicator, anomaly flag, missing sensor, or uncertainty zone triggered. Schedule confirmatory laboratory testing."
    else:
        level = "Routine review"
        severity = "emerald"
        summary = "Screening indicators align with historical potable profiles and normal ranges. Maintain standard monitoring (not regulatory certification)."
        triggered_rules.append({
            "rule_id": "R0_BASELINE_CLEAR",
            "title": "No screening warning rules triggered",
            "evidence": "Complete/high-confidence profile within normal bounds.",
        })

    return {
        "level": level,
        "severity": severity,
        "summary": summary,
        "triggered_rules": triggered_rules,
        "governance_note": "Laboratory testing prioritization indicator only — not an official drinking-water safety determination.",
    }
