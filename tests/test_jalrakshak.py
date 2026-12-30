"""End-to-end validation, inference, and artifact integrity tests for Project JalRakshak."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLUSTER_PROFILES_PATH,
    FEATURE_NAMES,
    METRICS_DIR,
    MLOPS_REGISTRY_PATH,
    SCHEMA_SUMMARY_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.inference import (
    analyze_batch_drift,
    explain_clf_vs_anomaly,
    load_bundle,
    predict_batch,
    predict_sample,
)


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


def test_stratified_split_is_disjoint_and_leak_free():
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    assert len(train_df) + len(test_df) == 3276
    assert set(train_df["sample_id"]).isdisjoint(set(test_df["sample_id"]))

    train_rate = train_df["Potability"].mean()
    test_rate = test_df["Potability"].mean()
    assert abs(train_rate - test_rate) < 0.005


def test_member1_excludes_potability_from_inputs():
    with open(METRICS_DIR / "member1_metrics.json", "r", encoding="utf-8") as f:
        m1 = json.load(f)
    assert "Potability" not in m1["input_features"]
    assert m1["target_feature"] not in m1["input_features"]
    model_names = {row["model"] for row in m1["comparison"]}
    assert {"DummyMedian", "LinearRegression", "Ridge", "RandomForestRegressor"}.issubset(model_names)
    assert "residual_skewness" in m1["residual_validation_test"]


def test_member2_covers_bciml503_module3_classifiers():
    with open(METRICS_DIR / "member2_metrics.json", "r", encoding="utf-8") as f:
        m2 = json.load(f)
    model_names = {row["model"] for row in m2["classifier_comparison"]}
    expected = {
        "LogisticRegression",
        "DecisionTreePruned",
        "GaussianNB",
        "KNeighborsClassifier",
        "BaggingClassifier",
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
    }
    assert expected.issubset(model_names)


def test_member3_profiles_and_apriori_and_hierarchical(bundle):
    with open(CLUSTER_PROFILES_PATH, "r", encoding="utf-8") as f:
        profiles = json.load(f)
    assert len(profiles) >= 2
    for prof in profiles.values():
        assert "unsafe" not in prof["profile_name"].lower()
        assert "not labeled 'safe' or 'unsafe'" in prof["labeling_note"].lower()

    with open(METRICS_DIR / "member3_metrics.json", "r", encoding="utf-8") as f:
        m3 = json.load(f)
    assert "Potability" not in m3["features_used"]
    assert "Potability" not in list(bundle.clusterer.feature_names_in_)
    assert {"StandardScaler", "MinMaxScaler", "RobustScaler"}.issubset(
        {row["scaler"] for row in m3["kmeans_sweep"]}
    )
    assert len(m3["hierarchical_comparison"]) >= 4
    apriori = m3["apriori_association_mining"]
    assert apriori["frequent_itemsets_count"] > 0
    assert apriori["closed_itemsets_count"] > 0
    assert len(apriori["top_rules"]) > 0


def test_module1_similarity_and_module5_drift_and_registry(bundle):
    with open(SCHEMA_SUMMARY_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    assert schema["similarity_and_scaling_audit"]["solids_raw_sq_distance_share_pct"] > 90.0
    assert len(schema["feature_selection_ranking"]) == len(FEATURE_NAMES)

    with open(MLOPS_REGISTRY_PATH, "r", encoding="utf-8") as f:
        reg = json.load(f)
    assert "environment" in reg
    assert len(reg["components"]) >= 4

    test_df = pd.read_csv(TEST_DATA_PATH).head(25)
    drift_ok = analyze_batch_drift(bundle, test_df)
    assert drift_ok["overall_status"] == "Stable"

    shifted_df = test_df.copy()
    shifted_df["Solids"] = shifted_df["Solids"] + 40000.0
    drift_alert = analyze_batch_drift(bundle, shifted_df)
    assert drift_alert["overall_status"] == "Drift Alert"


def test_valid_unseen_sample_inference(bundle):
    test_df = pd.read_csv(TEST_DATA_PATH)
    row = {feat: test_df.iloc[0][feat] for feat in FEATURE_NAMES}
    out = predict_sample(bundle, row)

    assert out["valid"] is True
    assert out["errors"] == []
    assert isinstance(out["regression"]["predicted_value"], float)
    assert out["classification"]["predicted_label"] in (0, 1)
    assert 0.0 <= out["classification"]["potable_probability"] <= 1.0
    assert isinstance(out["anomaly"]["is_anomaly"], bool)
    assert str(out["clustering"]["cluster_id"]) in bundle.cluster_profiles
    assert out["triage"]["level"] in {
        "Priority Lab Re-Test",
        "Confirmatory Lab Review",
        "Routine Screening Clear",
    }
    assert "not official drinking-water certification" in out["disclaimer"].lower()


def test_missing_sensor_imputation_and_bounds_warnings(bundle):
    sample = {
        "ph": None,
        "Hardness": 200.0,
        "Solids": 75000.0,  # outside observed max -> extrapolation warning
        "Chloramines": 7.0,
        "Sulfate": None,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 65.0,
        "Turbidity": 4.0,
    }
    out = predict_sample(bundle, sample)
    assert out["valid"] is True
    assert out["regression"]["measured_value"] is None
    assert any("missing" in w.lower() for w in out["warnings"])
    assert any("outside observed training range" in w.lower() for w in out["warnings"])


@pytest.mark.parametrize(
    "bad_override",
    [
        {"ph": -1.0},
        {"ph": 15.2},
        {"Solids": -100.0},
        {"Turbidity": "invalid_text"},
        {"ph": None, "Hardness": None, "Sulfate": None, "Trihalomethanes": None},  # only 5/9 provided
    ],
)
def test_validation_rejects_bad_or_sparse_inputs(bundle, bad_override):
    base = {
        "ph": 7.0,
        "Hardness": 195.0,
        "Solids": 20000.0,
        "Chloramines": 7.0,
        "Sulfate": 330.0,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 66.0,
        "Turbidity": 4.0,
    }
    base.update(bad_override)
    out = predict_sample(bundle, base)
    assert out["valid"] is False
    assert len(out["errors"]) >= 1


def test_disagreement_explainer_covers_all_four_states():
    states = [
        explain_clf_vs_anomaly(1, False),
        explain_clf_vs_anomaly(1, True),
        explain_clf_vs_anomaly(0, False),
        explain_clf_vs_anomaly(0, True),
    ]
    assert len({label for label, _ in states}) == 4
    assert "Disagree" in states[1][0]
    assert "Disagree" in states[2][0]


def test_batch_prediction_handles_mixed_valid_and_invalid_rows(bundle):
    test_df = pd.read_csv(TEST_DATA_PATH).head(4).copy()
    # Inject one invalid negative row on row 1
    test_df.loc[1, "ph"] = -3.0
    out_df = predict_batch(bundle, test_df)

    assert len(out_df) == 4
    assert out_df.loc[1, "status"] == "INVALID"
    assert out_df.loc[0, "status"] in {"OK", "WARNING"}


def test_streamlit_ui_renders_and_screens_sample():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py")).run(timeout=30)
    assert not at.exception
    assert len(at.warning) >= 1  # Mandatory screening disclaimer banner rendered

    # Submit valid preset sample via single-sample screening form button
    submit_btn = [b for b in at.button if "Run JalRakshak Screening" in b.label][0]
    submit_btn.click().run(timeout=30)
    assert not at.exception
    metric_labels = {m.label for m in at.metric}
    assert "Predicted ph" in metric_labels
    assert "Classifier Screening" in metric_labels
    assert "Assigned Group" in metric_labels

    # Enter invalid negative pH and confirm UI shows validation error without crashing
    ph_input = [t for t in at.text_input if t.key == "inp_ph"][0]
    ph_input.set_value("-5.0").run(timeout=30)
    submit_btn = [b for b in at.button if "Run JalRakshak Screening" in b.label][0]
    submit_btn.click().run(timeout=30)
    assert not at.exception
    assert len(at.error) >= 1

    # Click Batch unseen holdout button and confirm batch screening table renders
    holdout_btn = [b for b in at.button if "Run on Top 25 Unseen Holdout Rows" in b.label][0]
    holdout_btn.click().run(timeout=30)
    assert not at.exception
    assert "Samples Screened" in {m.label for m in at.metric}

    # Confirm all 10 diagnostic, EDA, feature-selection, dendrogram/Apriori PNGs render as data URIs
    embedded_imgs = [m.value for m in at.markdown if "data:image/png;base64," in m.value]
    assert len(embedded_imgs) == 10

