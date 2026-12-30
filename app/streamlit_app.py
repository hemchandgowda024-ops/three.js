"""Member 4 – Project JalRakshak Integrated Screening Dashboard (Streamlit)."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.config import (
    DISCLAIMER_TEXT,
    FEATURE_NAMES,
    FEATURE_SPECS,
    PLOTS_DIR,
    TEST_DATA_PATH,
)
from src.inference import (
    JalRakshakBundle,
    analyze_batch_drift,
    get_demo_presets,
    load_bundle,
    log_screening_telemetry,
    predict_batch,
    predict_sample,
)

st.set_page_config(
    page_title="Project JalRakshak | Water Quality Screening",
    page_icon="💧",
    layout="wide",
)


@st.cache_resource
def get_cached_bundle() -> JalRakshakBundle:
    """Load pre-trained M1-M3 pipelines and metadata once per Streamlit session."""
    return load_bundle()


@st.cache_data
def _encode_png_base64(path_str: str) -> str:
    """Encode saved PNG plot bytes as base64 to avoid /media GZip middleware issues."""
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _render_single_plot(container: Any, path: Path, alt_text: str) -> None:
    """Render one PNG plot cleanly via inline base64 data URI."""
    if path.exists():
        encoded = _encode_png_base64(str(path))
        container.markdown(
            f'<img src="data:image/png;base64,{encoded}" alt="{alt_text}" '
            'style="width:100%;height:auto;border-radius:6px;border:1px solid #e5e7eb;" />',
            unsafe_allow_html=True,
        )


def _render_plot_pair(plots: list[tuple[Path, str]]) -> None:
    """Render two evaluation plots side-by-side cleanly via inline data URIs."""
    cols = st.columns(len(plots))
    for col, (path, alt_text) in zip(cols, plots):
        _render_single_plot(col, path, alt_text)


def render_single_sample_tab(bundle: JalRakshakBundle) -> None:
    """Interactive single-sample water screening workflow with strict input validation."""
    st.subheader("Single Water Sample Screening")
    st.caption(
        "Enter physicochemical measurements below or pick an unseen holdout/edge-case preset. "
        "Leave a field blank to test missing-sensor imputation (minimum 6 of 9 values required)."
    )

    presets = get_demo_presets(bundle)
    preset_options = ["Custom / Blank Defaults"] + list(presets.keys())
    selected_preset = st.selectbox("Load Demo Preset (Unseen Holdout & Edge Cases):", preset_options)

    if selected_preset == "Custom / Blank Defaults":
        initial_values = {f: FEATURE_SPECS[f]["default"] for f in FEATURE_NAMES}
    else:
        initial_values = presets[selected_preset]

    # Sync text inputs cleanly whenever the selected preset changes
    if st.session_state.get("active_preset") != selected_preset:
        st.session_state["active_preset"] = selected_preset
        for feat in FEATURE_NAMES:
            val = initial_values.get(feat)
            st.session_state[f"inp_{feat}"] = "" if val is None else str(val)

    raw_sample = {}
    with st.form("single_sample_form"):
        cols = st.columns(3)
        for idx, feat in enumerate(FEATURE_NAMES):
            spec = FEATURE_SPECS[feat]
            t_stats = bundle.schema_summary["train_feature_stats"][feat]
            help_text = (
                f"Unit: {spec['unit']} | Physical min: {spec['physical_min']}"
                + (f", max: {spec['physical_max']}" if spec["physical_max"] is not None else "")
                + f" | Train range: [{t_stats['min']:.2f}, {t_stats['max']:.2f}]"
            )
            with cols[idx % 3]:
                raw_sample[feat] = st.text_input(
                    f"{spec['label']} ({feat})",
                    key=f"inp_{feat}",
                    help=help_text,
                )

        submitted = st.form_submit_button("Run JalRakshak Screening", type="primary")

    if not submitted:
        st.info("Adjust any value (try blank `pH`, `-5` for validation, or an extreme value) and click **Run JalRakshak Screening**.")
        return

    result = predict_sample(bundle, raw_sample)

    if not result["valid"]:
        st.error("Input Validation Failed — please correct the following errors:")
        for err in result["errors"]:
            st.write(f"- {err}")
        return

    if result["warnings"]:
        with st.expander(f"Input Cautions & Assumptions ({len(result['warnings'])})", expanded=True):
            for warn in result["warnings"]:
                st.warning(warn)

    triage = result["triage"]
    banner_fn = getattr(st, triage["severity"], st.info)
    banner_fn(f"**Screening Triage: {triage['level']}** — {triage['summary']}")

    col1, col2, col3 = st.columns(3)

    # Member 1 Card
    reg = result["regression"]
    with col1:
        st.markdown("### 1. Parameter Estimate (M1)")
        st.metric(label=f"Predicted {reg['target']}", value=f"{reg['predicted_value']:.3f}")
        if reg["measured_value"] is not None:
            st.write(f"**Measured {reg['target']}:** `{reg['measured_value']:.3f}`")
            st.write(f"**Residual (Measured - Pred):** `{reg['measured_minus_predicted']:+.3f}`")
        else:
            st.write(f"**Measured {reg['target']}:** Missing (`NaN`) — estimated above for screening context.")
        st.caption(
            f"Model: `{reg['model_name']}`. Note: Weak cross-feature correlation limits reconstruction R²; "
            "treat regression estimate as low-confidence reference."
        )

    # Member 2 Card
    clf = result["classification"]
    anom = result["anomaly"]
    with col2:
        st.markdown("### 2. Potability & Anomaly (M2)")
        st.metric(
            label="Classifier Screening",
            value=clf["label_text"],
            delta=f"P(Potable=1) = {clf['potable_probability']:.2%} (cutoff {clf['threshold_used']:.2f})",
        )
        st.write(f"**Isolation Forest:** `{anom['flag_text']}` (score `{anom['decision_score']:+.4f}`)")
        st.info(f"**{anom['agreement_label']}**: {anom['agreement_detail']}")

    # Member 3 Card
    clust = result["clustering"]
    with col3:
        st.markdown("### 3. Water Profile (M3)")
        st.metric(label="Assigned Group", value=f"Cluster {clust['cluster_id']}")
        st.write(f"**{clust['profile_name']}**")
        for trait in clust["key_traits"]:
            st.write(f"- {trait}")
        st.caption(clust["labeling_note"])


def render_batch_tab(bundle: JalRakshakBundle) -> None:
    """Batch CSV screening with automatic schema extraction and download."""
    st.subheader("Batch Water-Sample Screening")
    st.caption(
        "Upload a CSV containing the 9 physicochemical feature columns (`Potability` is ignored automatically if present), "
        "or screen a slice of the unseen holdout split."
    )

    col_a, col_b = st.columns([2, 1])
    uploaded = col_a.file_uploader("Upload CSV for Batch Screening", type=["csv"])
    use_holdout = col_b.button("Run on Top 25 Unseen Holdout Rows")

    df_in = None
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
    elif use_holdout and TEST_DATA_PATH.exists():
        df_in = pd.read_csv(TEST_DATA_PATH).head(25)
        st.info("Loaded first 25 rows from `data/processed/test.csv` (unseen holdout split; ground-truth column excluded from model inputs).")

    if df_in is None:
        return

    missing_cols = [c for c in FEATURE_NAMES if c not in df_in.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
        return

    results_df = predict_batch(bundle, df_in)
    drift_report = analyze_batch_drift(bundle, df_in)
    log_screening_telemetry(
        "batch_csv",
        {
            "samples_screened": int(len(results_df)),
            "priority_retest_count": int((results_df["triage_level"] == "Priority Lab Re-Test").sum()),
            "drift_status": drift_report["overall_status"],
        },
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples Screened", len(results_df))
    c2.metric("Priority Lab Re-Test", int((results_df["triage_level"] == "Priority Lab Re-Test").sum()))
    c3.metric("Validation Failures", int((results_df["status"] == "INVALID").sum()))
    c4.metric("Input Drift (Module 5)", drift_report["overall_status"], delta=f"Max |Z|={drift_report['max_abs_z_shift']:.2f}")

    st.dataframe(results_df, width="stretch")

    with st.expander("Module 5: MLOps Distribution & Data Drift Monitor", expanded=False):
        st.dataframe(pd.DataFrame(drift_report["features"]), width="stretch")

    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Screening Results CSV",
        data=csv_bytes,
        file_name="jalrakshak_batch_screening.csv",
        mime="text/csv",
    )


def render_diagnostics_tab(bundle: JalRakshakBundle) -> None:
    """Display quantitative metrics, comparisons, and plots across Members 1-3."""
    st.subheader("Team Evaluation Metrics & Visualizations")

    m1 = bundle.member1_metrics
    m2 = bundle.member2_metrics
    m3 = bundle.member3_metrics

    st.markdown(f"### Member 1 – Regression & Linearity Validation (`{m1['target_feature']}`)")
    st.write(f"Selected model: **`{m1['selected_model']}`** ({m1['train_non_null_rows']} train rows, {m1['test_non_null_rows']} test rows)")
    st.dataframe(pd.DataFrame(m1["comparison"]), width="stretch")
    res_val = m1.get("residual_validation_test", {})
    if res_val:
        st.caption(
            f"Validation of Regression Residuals: mean={res_val['residual_mean']:+.4f}, "
            f"std={res_val['residual_std']:.4f}, skewness={res_val['residual_skewness']:.4f}. "
            + res_val.get("inductive_bias_note", "")
        )
    st.info(m1["interpretation_note"])

    _render_plot_pair([
        (PLOTS_DIR / "member1_model_comparison.png", "Member 1 Model Comparison"),
        (PLOTS_DIR / "member1_pred_vs_actual.png", "Member 1 Actual vs Predicted and Permutation Importance"),
    ])

    st.divider()
    st.markdown("### Member 2 – Potability Classification & Isolation Forest")
    tm = m2["test_metrics_at_tuned_threshold"]
    st.write(
        f"Selected classifier: **`{m2['selected_classifier']}`** | Tuned probability threshold: **`{m2['decision_threshold']}`** | "
        f"Test ROC-AUC: **`{tm['roc_auc']:.4f}`** | Test Macro-F1: **`{tm['f1_macro']:.4f}`**"
    )
    st.dataframe(pd.DataFrame(m2["classifier_comparison"]), width="stretch")
    st.info(m2["anomaly_detection"]["why_they_disagree"])

    _render_plot_pair([
        (PLOTS_DIR / "member2_confusion_roc.png", "Member 2 Confusion Matrix and ROC Curves"),
        (PLOTS_DIR / "member2_clf_vs_anomaly.png", "Member 2 Classifier vs Anomaly Breakdown"),
    ])

    st.divider()
    st.markdown("### Member 3 – Unsupervised Water-Profile Clustering")
    st.write(
        f"Selected method: **`{m3['selected_algorithm']}`** | "
        f"Train Silhouette: **`{m3['train_silhouette']:.4f}`** | "
        f"Test Silhouette: **`{m3['test_silhouette']:.4f}`**"
    )
    profile_rows = [
        {
            "Cluster": p["cluster_id"],
            "Profile": p["profile_name"],
            "Train Samples": p["sample_count_train"],
            "Contextual Potability Rate": f"{p['contextual_train_potability_rate']:.1%}",
            "Top Trait": p["key_chemical_traits"][0] if p["key_chemical_traits"] else "",
        }
        for p in m3["cluster_profiles"].values()
    ]
    st.dataframe(pd.DataFrame(profile_rows), width="stretch")

    _render_plot_pair([
        (PLOTS_DIR / "member3_k_selection.png", "Member 3 K-Means Silhouette and Elbow Curves"),
        (PLOTS_DIR / "member3_cluster_profiles.png", "Member 3 Cluster Chemical Heatmap and PCA Projection"),
    ])

    col_hier, col_apriori = st.columns(2)
    _render_single_plot(
        col_hier,
        PLOTS_DIR / "member3_hierarchical_and_apriori.png",
        "Member 3 Hierarchical Ward Dendrogram and Apriori Association Rules",
    )
    apriori = m3.get("apriori_association_mining", {})
    with col_apriori:
        st.markdown("#### Module 4: Hierarchical Comparison & Apriori Association Rules")
        if m3.get("hierarchical_comparison"):
            st.dataframe(pd.DataFrame(m3["hierarchical_comparison"]), width="stretch")
        if apriori:
            st.caption(
                f"Apriori (min_support={apriori['min_support']}, min_conf={apriori['min_confidence']}): "
                f"**{apriori['frequent_itemsets_count']}** frequent itemsets, "
                f"**{apriori['closed_itemsets_count']}** closed itemsets, "
                f"**{apriori['rules_count']}** confident rules."
            )
            if apriori.get("top_rules"):
                st.dataframe(pd.DataFrame(apriori["top_rules"][:6]), width="stretch")


def render_ethics_tab(bundle: JalRakshakBundle) -> None:
    """Document data quality, BCIML503 CO1-CO5 alignment, MLOps registry, and limitations."""
    st.subheader("QA, BCIML503 Syllabus MLOps, and Screening Limitations")
    schema = bundle.schema_summary

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", schema["raw_rows"])
    c2.metric("Complete Cases (No NaN)", schema["complete_cases_raw"])
    c3.metric("Block Runs in Raw CSV", schema["potability_block_runs_in_raw_csv"])
    c4.metric("Train / Test Split", f"{schema['train_rows']} / {schema['test_rows']}")

    _render_plot_pair([
        (PLOTS_DIR / "eda_missing_and_class.png", "Missingness Rate and Class Distribution"),
        (PLOTS_DIR / "eda_train_correlation.png", "Training Split Pearson Correlation Matrix"),
    ])

    col_fs, col_sim = st.columns(2)
    _render_single_plot(
        col_fs,
        PLOTS_DIR / "eda_feature_selection_and_scaling.png",
        "Module 5 Mutual Information Feature Selection and Module 1 Scaled Dissimilarity",
    )
    with col_sim:
        st.markdown("#### Module 1: Data Types & Distance Scaling Audit")
        sim = schema.get("similarity_and_scaling_audit", {})
        if sim:
            st.info(sim.get("takeaway", ""))
            st.dataframe(
                pd.DataFrame([
                    {
                        "Metric": "Euclidean Distance",
                        "Raw (Unscaled)": round(sim["centroid_euclidean_raw"], 3),
                        "Standardized": round(sim["centroid_euclidean_scaled"], 4),
                    },
                    {
                        "Metric": "Manhattan Distance",
                        "Raw (Unscaled)": round(sim["centroid_manhattan_raw"], 3),
                        "Standardized": round(sim["centroid_manhattan_scaled"], 4),
                    },
                    {
                        "Metric": "Cosine Distance",
                        "Raw (Unscaled)": round(sim["centroid_cosine_raw"], 6),
                        "Standardized": round(sim["centroid_cosine_scaled"], 4),
                    },
                ]),
                width="stretch",
            )

    env = bundle.mlops_registry.get("environment", {})
    if env:
        st.markdown("#### Module 5: MLOps Version Management & Reproducibility Registry")
        st.dataframe(pd.DataFrame([env]), width="stretch")

    st.markdown(
        """
### BCIML503 Modules 1–5 & CO1–CO5 Alignment
| Course Outcome / Module | Implementation in Project JalRakshak |
|---|---|
| **CO1 / Module 1** | Data quality & missingness audit, IQR outlier audit, continuous vs nominal data types, raw vs scaled Euclidean/Manhattan/Cosine distance proof, `Pipeline` preprocessing. |
| **CO2 / Module 2** | `LinearRegression` + `Ridge` + tree-ensemble regression predicting missing/reference `ph`, Pearson vs Spearman linearity check, residual validation, inductive bias documentation. |
| **CO3 / Module 3** | Multi-family classification comparison: Pruned `DecisionTreeClassifier`, `GaussianNB` (Bayes), `KNeighborsClassifier`, `BaggingClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier` + `LogisticRegression`, OOF threshold tuning, plus `IsolationForest`. |
| **CO2–CO3 / Module 4** | Partitioning (`KMeans`), Hierarchical (`AgglomerativeClustering` + Ward dendrogram), Density (`DBSCAN`), and `Apriori` frequent/closed itemset & association rule mining. |
| **CO4–CO5 / Module 5** | Team 4-component MLOps architecture: SHA-256 dataset/version registry (`mlops_registry.json`), batch data-drift monitor, automated `pytest` + `AppTest` verification, strict validation & ethical boundaries. |

### Key Engineering & QA Safeguards
1. **Prevented Block-Order Split Leakage**: Raw CSV rows are grouped into contiguous `Potability` runs; splitting without shuffling corrupts train/test distributions. JalRakshak enforces one canonical 80/20 **stratified shuffled split** (`random_state=42`).
2. **Prevented Imputation & Scaling Leakage**: Over 38% of rows contain missing values (`Sulfate`: 781, `ph`: 491, `Trihalomethanes`: 162). All imputers and scalers sit inside `scikit-learn` `Pipeline` objects fit strictly on training folds.
3. **Target Leakage Exclusion**: `Potability` is excluded from Member 1 regression features and Member 3 unsupervised clustering inputs. Member 1 drops rows missing ground-truth `ph` rather than evaluating on imputed targets.
4. **Honest Metric Selection**: Accuracy alone is misleading under 61/39 class imbalance and weak linear correlation (`|r| <= 0.034`). Member 2 tunes thresholds cleanly on out-of-fold training probabilities to balance recall/F1; Member 1 compares models against `DummyMedian` and `LinearRegression` and reports weak cross-feature `R²` transparently.

### Ethical Considerations & Operational Limits
- **Not Official Certification**: This prototype prioritizes water samples for laboratory testing; it does **not** certify drinking-water potability under BIS, WHO, or EPA standards.
- **No Unsubstantiated 'Unsafe' Cluster Labels**: Water-profile clusters describe chemical patterns only.
- **Missing Regional & Unit Metadata**: `water_potability.csv` omits collection geography, timestamps, and verified lab unit headers; do not represent these benchmark patterns as local community measurements without recalibration.
- **False-Negative Sensitivity**: Thresholds and triage rules prioritize surfacing anomalies and uncertain samples for human lab review rather than issuing high-confidence clearance.
- **Third-Party Software Disclosures**: Built with Python, `pandas`, `numpy`, `scipy`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, and `streamlit` on the public Water Potability CSV dataset.
        """
    )


def main() -> None:
    st.title("💧 Project JalRakshak — Water Quality Screening Prototype")
    st.caption("Social Impact ML Hackathon | Intelligent Water Quality Screening & Triage")
    st.warning(DISCLAIMER_TEXT)

    try:
        bundle = get_cached_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    tab_single, tab_batch, tab_diag, tab_ethics = st.tabs([
        "Single Sample Screening",
        "Batch CSV Screening",
        "Model Performance & Plots",
        "QA, Syllabus MLOps & Limitations",
    ])

    with tab_single:
        render_single_sample_tab(bundle)
    with tab_batch:
        render_batch_tab(bundle)
    with tab_diag:
        render_diagnostics_tab(bundle)
    with tab_ethics:
        render_ethics_tab(bundle)


if __name__ == "__main__":
    main()
