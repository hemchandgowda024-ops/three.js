import { useState } from "react";
import { ArrowRight, Cpu, RefreshCw } from "lucide-react";
import { triggerMlopsRetrain } from "../api.js";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";
import { MlopsLifecycle3D } from "../visualizations/MlLabScenes3D.tsx";

export default function ModelPerformancePage({
  evaluations,
  presetsMeta,
  history = [],
  onRefreshEvaluations,
  onNavigatePage,
  reducedMotion = false,
  force2D = false,
}) {
  const [activeStage, setActiveStage] = useState(0);
  const [retraining, setRetraining] = useState(false);
  const [retrainMsg, setRetrainMsg] = useState(null);

  const reg = evaluations?.mlops_registry || {};
  const env = reg.environment || {};
  const m1 = evaluations?.member1 || {};
  const m2 = evaluations?.member2 || {};
  const m3 = evaluations?.member3 || {};
  const events = evaluations?.monitoring_events || [];

  const stages = [
    {
      name: "Dataset",
      summary: "Canonical 3,276-row historical water_potability.csv verified with SHA-256 provenance.",
      details: [
        `Raw Data SHA-256 (16): ${env.raw_data_sha256_16 || "recorded in mlops_registry.json"}`,
        "Raw CSV is never overwritten; 16 contiguous Potability runs audited.",
      ],
    },
    {
      name: "Preprocessing",
      summary: "Stratified 80/20 split (seed=42), train-only median imputation (+missing flags), and Pipeline scaling.",
      details: [
        `Train Split SHA-256 (16): ${env.train_split_sha256_16 || "recorded"}`,
        "Scalers: RobustScaler, StandardScaler, MinMaxScaler encapsulated inside sklearn Pipelines.",
      ],
    },
    {
      name: "Training",
      summary: "Modular Member 1–3 training scripts fit regression, classification, anomaly & clustering models.",
      details: [
        `Member 1: 7 regressors evaluated (${m1.selected_model} selected via 5-fold CV RMSE)`,
        `Member 2: 8 classifiers + IsolationForest | Member 3: KMeans + DBSCAN + Hierarchical + Apriori`,
      ],
    },
    {
      name: "Evaluation",
      summary: "Held-out unseen test evaluation (n=656) using MAE/RMSE/R², ROC-AUC, Macro-F1 & Silhouette.",
      details: [
        `Classifier Test ROC-AUC: ${m2.test_metrics_at_tuned_threshold?.roc_auc?.toFixed(4) || "-"} (cutoff ${m2.decision_threshold})`,
        `Clustering Test Silhouette: ${m3.test_silhouette?.toFixed(4) || "-"}`,
      ],
    },
    {
      name: "Model Registry",
      summary: "Joblib pipelines persisted in models/ & artifacts/ with JSON metrics & experiment registry.",
      details: [
        `Model Version: ${env.model_version || evaluations?.model_version || "1.1.0-bciml503"}`,
        `Python ${env.python || "3.14"} • scikit-learn ${env.scikit_learn || "-"}`,
      ],
    },
    {
      name: "Deployment",
      summary: "Python FastAPI REST service + SQLite persistence + React Three Fiber 3D intelligence UI.",
      details: [
        "Endpoints: /api/predict/analyze, /api/predict/what-if, /api/batch, /api/ml/*, /api/report/*",
        "Models loaded once at startup without retraining.",
      ],
    },
    {
      name: "Monitoring",
      summary: "Batch Z-shift drift checks, SQLite prediction history & operational telemetry log.",
      details: [
        `Saved SQLite predictions: ${history.length} | Logged batch drift events: ${events.length}`,
        "Idle state displays actual recorded events only (no simulated fake telemetry).",
      ],
    },
  ];

  async function handleRetrain() {
    setRetraining(true);
    setRetrainMsg(null);
    try {
      const res = await triggerMlopsRetrain();
      setRetrainMsg(
        `Retrained v${res.model_version}: ${res.member1_model}, ${res.member2_model}, ${res.member3_model}`
      );
      if (onRefreshEvaluations) await onRefreshEvaluations();
    } catch (err) {
      setRetrainMsg(`Retrain failed: ${err.message}`);
    } finally {
      setRetraining(false);
    }
  }

  const fallback2D = (
    <div className="p-4 flex flex-wrap items-center gap-2">
      {stages.map((st, idx) => (
        <div key={st.name} className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setActiveStage(idx)}
            className={`rounded-xl px-3 py-2 text-xs font-bold border cursor-pointer ${
              activeStage === idx ? "bg-[#00E5A0] text-[#030712] border-[#00E5A0]" : "border-slate-500/30"
            }`}
          >
            {idx + 1}. {st.name}
          </button>
          {idx < stages.length - 1 && <ArrowRight className="w-3.5 h-3.5 opacity-50" />}
        </div>
      ))}
    </div>
  );

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      {/* 3D MLOps Lifecycle Visualization */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <Cpu className="w-5 h-5 text-[#00E5FF]" /> 3D MLOps Control Centre
            </h2>
            <p className="text-xs opacity-75">
              Click any holographic lifecycle stage below to inspect real version provenance, metrics, and experiment records.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {onNavigatePage && (
              <button
                type="button"
                onClick={() => onNavigatePage("batch")}
                className="rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-3.5 py-2 text-xs font-semibold text-[#00E5FF] cursor-pointer"
              >
                Open Batch Drift Monitor →
              </button>
            )}
            <button
              type="button"
              onClick={handleRetrain}
              disabled={retraining}
              className="rounded-xl bg-[#00E5A0] text-[#030712] px-4 py-2 text-xs font-bold hover:brightness-110 disabled:opacity-50 flex items-center gap-1.5 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${retraining ? "animate-spin" : ""}`} />
              {retraining ? "Running Pipeline Retraining..." : "Run Pipeline Retrain"}
            </button>
          </div>
        </div>

        {retrainMsg && (
          <div className="mb-4 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3 text-xs text-emerald-300">
            {retrainMsg}
          </div>
        )}

        <MlopsLifecycle3D
          stages={stages}
          activeStage={activeStage}
          onSelectStage={setActiveStage}
          reducedMotion={reducedMotion}
          force2D={force2D}
          fallback2D={fallback2D}
        />

        <div className="mt-4 rounded-2xl border border-cyan-500/35 bg-[#071B2E]/70 p-4 space-y-2 text-xs">
          <div className="text-sm font-bold text-[#00E5FF]">
            Stage {activeStage + 1}: {stages[activeStage].name}
          </div>
          <p className="opacity-90 m-0">{stages[activeStage].summary}</p>
          <ul className="list-disc pl-5 space-y-1 font-mono text-[11px] opacity-80">
            {stages[activeStage].details.map((d, i) => (
              <li key={i}>{d}</li>
            ))}
          </ul>
        </div>
      </GlassCard>

      {/* Version Registry & Reproducibility */}
      <GlassCard>
        <h3 className="font-bold text-base mb-3">Model Version Registry &amp; Experiment Provenance</h3>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs mb-4">
          <div className="rounded-xl border border-slate-500/20 p-3">
            <span className="opacity-65 block">Model Version</span>
            <strong className="font-mono text-[#00E5FF]">{env.model_version}</strong>
          </div>
          <div className="rounded-xl border border-slate-500/20 p-3">
            <span className="opacity-65 block">Python / Scikit-Learn</span>
            <strong className="font-mono">{env.python} / {env.scikit_learn}</strong>
          </div>
          <div className="rounded-xl border border-slate-500/20 p-3">
            <span className="opacity-65 block">Raw Data SHA-256</span>
            <strong className="font-mono">{env.raw_data_sha256_16}</strong>
          </div>
          <div className="rounded-xl border border-slate-500/20 p-3">
            <span className="opacity-65 block">Train Split SHA-256</span>
            <strong className="font-mono">{env.train_split_sha256_16}</strong>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 text-left">Tracked Component</th>
                <th className="py-2 text-left">Recorded UTC</th>
                <th className="py-2 text-left">Selected / Key Output</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(reg.components || {}).map(([compName, meta]) => (
                <tr key={compName} className="border-b border-slate-500/10">
                  <td className="py-2 font-semibold">{compName}</td>
                  <td className="py-2 font-mono">{meta.recorded_utc}</td>
                  <td className="py-2 font-mono opacity-85">
                    {meta.selected_model || meta.selected_classifier || meta.selected_algorithm || `${meta.raw_rows} rows split`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Real Recorded Monitoring Events */}
      <GlassCard>
        <h3 className="font-bold text-base mb-1">Recorded Monitoring Events (monitoring_log.jsonl)</h3>
        <p className="text-xs opacity-70 mb-3">Displays real recorded batch/drift events without fabricating live telemetry.</p>
        {events.length ? (
          <div className="overflow-x-auto max-h-64">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-500/20 opacity-75">
                  <th className="py-1.5 text-left">Timestamp UTC</th>
                  <th className="py-1.5 text-left">Source</th>
                  <th className="py-1.5 text-left">Processed</th>
                  <th className="py-1.5 text-left">Anomalies</th>
                  <th className="py-1.5 text-left">Drift Status</th>
                </tr>
              </thead>
              <tbody>
                {events.map((ev, i) => (
                  <tr key={i} className="border-b border-slate-500/10">
                    <td className="py-1.5 font-mono">{ev.timestamp_utc}</td>
                    <td className="py-1.5 font-mono">{ev.source}</td>
                    <td className="py-1.5 font-mono">{ev.total_processed}</td>
                    <td className="py-1.5 font-mono text-[#FFB020]">{ev.anomaly_count}</td>
                    <td className="py-1.5 font-semibold text-[#00E5A0]">{ev.drift_status || "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-slate-500/30 p-5 text-center text-xs opacity-75">
            No monitoring events logged yet. Run a Batch CSV or Holdout scan to log real drift telemetry.
          </div>
        )}
      </GlassCard>
    </div>
  );
}
