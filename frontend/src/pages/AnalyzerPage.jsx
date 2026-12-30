import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, FileText, RotateCcw, Sparkles } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { analyzeWaterSample } from "../api.js";
import { ComponentUnavailable, GlassCard, MandatoryDisclaimer, PriorityBadge } from "../components/UiPrimitives.jsx";
import WaterDigitalTwin3D, {
  buildTwinTelemetryNodes,
  formatMetricValue,
  formatOrdinal,
  resolveScreeningColor,
} from "../visualizations/WaterDigitalTwin3D.tsx";

export const FEATURE_DESCRIPTIONS = {
  ph: "Acid-base balance of water (0-14 scale).",
  Hardness: "Capacity to precipitate soap; mainly dissolved Ca/Mg salts.",
  Solids: "Total dissolved minerals and organic matter (TDS).",
  Chloramines: "Disinfectant concentration formed by chlorine + ammonia.",
  Sulfate: "Naturally occurring dissolved mineral sulfate.",
  Conductivity: "Ability to conduct electrical current from dissolved ions.",
  Organic_carbon: "Total carbon present in organic compounds (TOC).",
  Trihalomethanes: "Chlorination disinfection byproduct chemicals (THMs).",
  Turbidity: "Cloudiness / suspended light-scattering particles.",
};

export default function AnalyzerPage({
  presetsMeta,
  summary,
  sharedSample,
  onSyncSharedSample,
  onAnalysisSaved,
  onOpenReport,
  onNavigatePage,
  reducedMotion = false,
  force2D = false,
}) {
  const features = presetsMeta?.feature_names || [];
  const specs = presetsMeta?.feature_specs || {};
  const presets = presetsMeta?.presets || {};
  const presetKeys = Object.keys(presets);
  const stats = useMemo(
    () => summary?.descriptive_stats?.reduce((acc, row) => ({ ...acc, [row.feature]: row }), {}) || {},
    [summary]
  );

  const [selectedPreset, setSelectedPreset] = useState(presetKeys[0] || "");
  const [values, setValues] = useState(() => sharedSample || {});
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [apiErr, setApiErr] = useState(null);
  const [selectedNode, setSelectedNode] = useState(features[0] || "ph");

  useEffect(() => {
    if (sharedSample && Object.keys(sharedSample).length > 0) {
      setValues(sharedSample);
    } else if (features.length) {
      const init = {};
      features.forEach((f) => {
        init[f] = String(specs[f]?.default ?? "");
      });
      setValues(init);
    }
  }, [features, specs]); // eslint-disable-line react-hooks/exhaustive-deps

  function loadPreset(key) {
    const chosen = presets[key];
    if (!chosen) return;
    setSelectedPreset(key);
    const next = {};
    features.forEach((f) => {
      next[f] = chosen[f] === null || chosen[f] === undefined ? "" : String(chosen[f]);
    });
    setValues(next);
    onSyncSharedSample(next);
    setResult(null);
    setApiErr(null);
  }

  function resetToDefaults() {
    const next = {};
    features.forEach((f) => {
      next[f] = String(specs[f]?.default ?? "");
    });
    setValues(next);
    onSyncSharedSample(next);
    setResult(null);
    setApiErr(null);
  }

  function updateField(feat, rawStr) {
    const next = { ...values, [feat]: rawStr };
    setValues(next);
    onSyncSharedSample(next);
  }

  async function handleAnalyze(e) {
    e.preventDefault();
    setLoading(true);
    setApiErr(null);
    try {
      const payload = {};
      features.forEach((f) => {
        const s = (values[f] ?? "").toString().trim();
        payload[f] = s === "" ? null : s;
      });
      const out = await analyzeWaterSample(payload, { saveToHistory: true, sourceTag: "water_sample_analyzer" });
      setResult(out);
      if (out.valid) onAnalysisSaved();
    } catch (err) {
      setApiErr(err.message);
    } finally {
      setLoading(false);
    }
  }

  const telemetryNodes = useMemo(
    () =>
      buildTwinTelemetryNodes(
        features,
        specs,
        stats,
        values,
        result?.water_dna || [],
        result?.explainable_ai?.local_contributions || [],
        FEATURE_DESCRIPTIONS
      ),
    [features, specs, stats, values, result]
  );

  const activeNodeInfo = telemetryNodes.find((n) => n.feature === selectedNode) || telemetryNodes[0];
  const dropletColor = loading
    ? "#00E5FF"
    : resolveScreeningColor(
        result?.laboratory_priority?.level,
        result?.anomaly?.is_anomaly,
        Boolean(result?.valid)
      );

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      {/* Split-Screen Laboratory Interface */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* LEFT SECTION: Controls, Sliders, Inputs */}
        <GlassCard className="xl:col-span-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-xl font-bold">Water Sample Laboratory Inputs</h2>
              <p className="text-xs opacity-75">
                Adjust sliders or type values. Leave blank to trigger pipeline median imputation (min 6 of 9).
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                id="analyzer-preset-select"
                value={selectedPreset}
                onChange={(e) => loadPreset(e.target.value)}
                className="themed-input rounded-xl px-3 py-2 text-xs font-semibold max-w-[230px]"
              >
                {presetKeys.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => loadPreset(selectedPreset || presetKeys[0])}
                className="rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-[#00E5FF] hover:bg-cyan-500/25 cursor-pointer"
              >
                Load Sample
              </button>
              <button
                type="button"
                onClick={resetToDefaults}
                className="rounded-xl border border-slate-500/30 px-3 py-2 text-xs font-semibold hover:bg-slate-500/10 flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset
              </button>
            </div>
          </div>

          <form onSubmit={handleAnalyze} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {features.map((feat) => {
                const spec = specs[feat] || {};
                const st = stats[feat] || { min: 0, max: 100, median: 50 };
                const raw = values[feat] ?? "";
                const numVal = raw === "" || Number.isNaN(Number(raw)) ? st.median : Number(raw);
                const stepSize = st.max > 1000 ? 50 : st.max > 100 ? 1 : 0.05;
                const isActive = selectedNode === feat;

                return (
                  <div
                    key={feat}
                    onMouseEnter={() => setSelectedNode(feat)}
                    className={`rounded-xl border p-3 transition space-y-1.5 ${
                      isActive
                        ? "border-[#00E5FF]/55 bg-[#00E5FF]/5"
                        : "border-slate-500/20 bg-slate-900/25"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <label htmlFor={`analyzer-input-${feat}`} className="text-xs font-semibold truncate">
                        {spec.label} <span className="opacity-60">({feat})</span>
                      </label>
                      <span className="text-[10px] font-mono text-[#38BDF8] shrink-0">{spec.unit}</span>
                    </div>
                    <div className="flex items-center gap-2.5">
                      <input
                        id={`analyzer-input-${feat}`}
                        type="text"
                        value={raw}
                        placeholder="NaN"
                        onChange={(e) => updateField(feat, e.target.value)}
                        className="themed-input w-24 rounded-lg px-2 py-1 text-xs font-mono"
                      />
                      <input
                        type="range"
                        aria-label={`${feat} slider`}
                        min={st.min}
                        max={st.max}
                        step={stepSize}
                        value={Math.max(st.min, Math.min(st.max, numVal))}
                        onChange={(e) => updateField(feat, e.target.value)}
                        className="flex-1"
                      />
                    </div>
                    <div className="flex justify-between text-[10px] opacity-60 font-mono">
                      <span>Min {st.min}</span>
                      <span>Med {st.median}</span>
                      <span>Max {st.max}</span>
                    </div>
                  </div>
                );
              })}
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-2xl bg-gradient-to-r from-[#00E5FF] to-[#00E5A0] px-6 py-3 text-sm font-bold text-[#030712] shadow-lg shadow-cyan-500/20 hover:brightness-110 disabled:opacity-60 flex items-center justify-center gap-2 cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              {loading ? "Scanning Water Sample via ML Pipelines..." : "Analyze Water Sample"}
            </button>
          </form>
        </GlassCard>

        {/* RIGHT SECTION: Live 3D Water Digital Twin + Telemetry Inspector + Results */}
        <div className="xl:col-span-6 space-y-5">
          <GlassCard className="p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div>
                <h3 className="text-base font-bold">Live 3D Water Digital Twin</h3>
                <p className="text-[11px] opacity-75">
                  Statistical parameter constellation (not a physical molecular simulation). Click any node to inspect.
                </p>
              </div>
              {result?.valid && <PriorityBadge level={result.laboratory_priority.level} />}
            </div>

            <WaterDigitalTwin3D
              mode="full"
              accentHex={dropletColor}
              nodes={telemetryNodes}
              selectedFeature={selectedNode}
              onSelectFeature={setSelectedNode}
              scanning={loading}
              reducedMotion={reducedMotion}
              force2D={force2D}
              heightClass="h-[360px]"
              label={
                loading
                  ? "SCANNING SAMPLE..."
                  : result?.valid
                  ? `P(Potable=1): ${(result.classification.potable_probability * 100).toFixed(1)}%`
                  : "Awaiting Analysis"
              }
              sublabel={
                loading
                  ? "Running Member 1-3 scikit-learn pipelines"
                  : result?.valid
                  ? `${result.anomaly.flag_text} • Cluster ${result.clustering.cluster_id}`
                  : "Drag to orbit • Click any of the 9 holographic nodes"
              }
            />

            {/* Selected Node Telemetry Inspector */}
            {activeNodeInfo && (
              <div className="mt-3 rounded-xl border border-cyan-500/30 bg-[#030712]/55 p-3 text-xs grid grid-cols-2 sm:grid-cols-4 gap-2">
                <div>
                  <span className="opacity-65 block text-[10px]">Parameter</span>
                  <strong className="text-[#00E5FF]">{activeNodeInfo.label}</strong>
                </div>
                <div>
                  <span className="opacity-65 block text-[10px]">Measurement</span>
                  <strong className="font-mono">
                    {formatMetricValue(activeNodeInfo.value, activeNodeInfo.feature)} {activeNodeInfo.unit}
                  </strong>
                </div>
                <div>
                  <span className="opacity-65 block text-[10px]">Dataset Mean / %ile</span>
                  <strong className="font-mono">
                    {activeNodeInfo.datasetMean.toFixed(2)} ({formatOrdinal(activeNodeInfo.percentile)})
                  </strong>
                </div>
                <div>
                  <span className="opacity-65 block text-[10px]">Model Contribution</span>
                  <strong className="font-mono text-[#00E5A0]">
                    {activeNodeInfo.modelContribution !== null
                      ? `${activeNodeInfo.modelContribution >= 0 ? "+" : ""}${activeNodeInfo.modelContribution}`
                      : "Run Analyze"}
                  </strong>
                </div>
                <div className="col-span-2 sm:col-span-4 text-[11px] opacity-80 pt-1 border-t border-slate-700/40">
                  {activeNodeInfo.description}
                </div>
              </div>
            )}
          </GlassCard>

          {apiErr && (
            <div className="rounded-xl border border-red-500/40 bg-red-500/15 p-4 text-sm text-red-300">
              Error: {apiErr}
            </div>
          )}

          {result && !result.valid && (
            <div className="rounded-xl border border-red-500/40 bg-red-500/15 p-4 text-sm text-red-300">
              <strong>Input Validation Failed:</strong>
              <ul className="mt-2 list-disc pl-5">
                {result.errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Smooth Transition Screening Results */}
      <AnimatePresence>
        {result && result.valid && (
          <motion.div
            initial={reducedMotion ? false : { opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.35 }}
            className="space-y-6"
          >
            {result.warnings?.length > 0 && (
              <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-xs text-amber-200 space-y-1">
                <div className="font-bold flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-[#FFB020]" />
                  Distribution &amp; Imputation Cautions ({result.warnings.length})
                </div>
                <ul className="list-disc pl-5">
                  {result.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Laboratory Priority + Triggered Rules */}
            <GlassCard>
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-3">
                    <span className="font-mono text-xs opacity-70">ID: {result.sample_uid}</span>
                    <PriorityBadge level={result.laboratory_priority.level} />
                    <span className="text-xs opacity-75">
                      Completeness: {result.data_completeness.provided_count}/{result.data_completeness.total_count} sensors (
                      {result.data_completeness.completeness_pct}%)
                    </span>
                  </div>
                  <p className="text-sm font-medium mt-1">{result.laboratory_priority.summary}</p>
                  <p className="text-[11px] opacity-70">{result.laboratory_priority.governance_note}</p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => onOpenReport(result.sample_uid)}
                    className="rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-4 py-2 text-xs font-bold text-[#00E5FF] flex items-center gap-1.5 cursor-pointer"
                  >
                    <FileText className="w-4 h-4" /> Printable Report
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigatePage("twin")}
                    className="rounded-xl border border-slate-500/30 px-4 py-2 text-xs font-semibold hover:bg-slate-500/10 cursor-pointer"
                  >
                    Open 3D DNA Twin →
                  </button>
                </div>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-500/20">
                <div className="text-xs font-bold uppercase tracking-wider opacity-75 mb-2">Exact Triggered Priority Rules</div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                  {result.laboratory_priority.triggered_rules.map((r) => (
                    <div key={r.rule_id} className="rounded-lg border border-slate-500/20 bg-slate-900/25 px-3 py-2 text-xs">
                      <span className="font-mono font-bold text-[#00E5FF]">{r.rule_id}</span> — <strong>{r.title}</strong>
                      <div className="opacity-75 mt-0.5">{r.evidence}</div>
                    </div>
                  ))}
                </div>
              </div>
            </GlassCard>

            {/* M1, M2 Classifier, M2 Anomaly, M3 Cluster Cards */}
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
              <GlassCard>
                <div className="text-[11px] uppercase font-bold opacity-65">Member 2 • Potability</div>
                {result.classification.available ? (
                  <>
                    <div className="mt-1 font-display text-lg font-bold">{result.classification.label_text}</div>
                    <div className="mt-1 text-2xl font-mono font-bold text-[#00E5FF]">
                      {(result.classification.potable_probability * 100).toFixed(2)}%
                    </div>
                    <div className="text-xs opacity-70 mt-1">
                      Model: {result.classification.model_name} (cutoff {result.classification.threshold_used})
                    </div>
                  </>
                ) : (
                  <ComponentUnavailable title="Classifier" message={result.classification.message} />
                )}
              </GlassCard>

              <GlassCard>
                <div className="text-[11px] uppercase font-bold opacity-65">Member 1 • Regression pH</div>
                {result.regression.available ? (
                  <>
                    <div className="mt-1 font-mono text-2xl font-bold text-[#38BDF8]">
                      Pred pH: {result.regression.predicted_value.toFixed(3)}
                    </div>
                    <div className="text-xs mt-1">
                      <strong>Measured pH:</strong>{" "}
                      {result.regression.measured_value !== null ? result.regression.measured_value.toFixed(3) : "Imputed"}
                    </div>
                    {result.regression.measured_minus_predicted !== null && (
                      <div className="text-xs opacity-75 font-mono">
                        Delta: {result.regression.measured_minus_predicted >= 0 ? "+" : ""}
                        {result.regression.measured_minus_predicted.toFixed(3)}
                      </div>
                    )}
                    <div className="text-[11px] opacity-65 mt-1">Model: {result.regression.model_name}</div>
                  </>
                ) : (
                  <ComponentUnavailable title="Regressor" message={result.regression.message} />
                )}
              </GlassCard>

              <GlassCard>
                <div className="text-[11px] uppercase font-bold opacity-65">Member 2 • Isolation Forest</div>
                {result.anomaly.available ? (
                  <>
                    <div className={`mt-1 font-display text-lg font-bold ${result.anomaly.is_anomaly ? "text-[#FF4757]" : "text-[#00E5A0]"}`}>
                      {result.anomaly.flag_text}
                    </div>
                    <div className="mt-1 text-xl font-mono font-bold">
                      Score: {result.anomaly.decision_score >= 0 ? "+" : ""}
                      {result.anomaly.decision_score.toFixed(4)}
                    </div>
                    <div className="text-xs opacity-80 mt-2">{result.anomaly.agreement_label}</div>
                  </>
                ) : (
                  <ComponentUnavailable title="Anomaly Detector" message={result.anomaly.message} />
                )}
              </GlassCard>

              <GlassCard>
                <div className="text-[11px] uppercase font-bold opacity-65">Member 3 • Water Cluster</div>
                {result.clustering.available ? (
                  <>
                    <div className="mt-1 font-display text-lg font-bold text-[#00E5FF]">
                      Cluster {result.clustering.cluster_id}
                    </div>
                    <div className="text-xs font-semibold mt-0.5">{result.clustering.profile_name}</div>
                    <ul className="mt-2 text-[11px] opacity-80 list-disc pl-4 space-y-0.5">
                      {result.clustering.key_traits.slice(0, 2).map((t, i) => (
                        <li key={i}>{t}</li>
                      ))}
                    </ul>
                  </>
                ) : (
                  <ComponentUnavailable title="Clustering" message={result.clustering.message} />
                )}
              </GlassCard>
            </div>

            {/* Explainable AI: Local SHAP/Sensitivity vs Global Permutation */}
            <GlassCard>
              <div className="mb-4">
                <h3 className="text-lg font-bold">Why this prediction? (Explainable AI)</h3>
                <p className="text-xs opacity-75">
                  Method: {result.explainable_ai.method}. {result.explainable_ai.causality_caveat}
                </p>
              </div>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div>
                  <h4 className="text-xs font-bold uppercase tracking-wider opacity-75 mb-2">
                    Local Parameter Contributions (Delta vs Training Median)
                  </h4>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={result.explainable_ai.local_contributions} layout="vertical">
                        <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                        <XAxis type="number" tick={{ fontSize: 10 }} />
                        <YAxis type="category" dataKey="feature" width={105} tick={{ fontSize: 10 }} />
                        <ReferenceLine x={0} stroke="#94a3b8" />
                        <Tooltip />
                        <Bar dataKey="local_prob_contribution" name="Local Prob Shift">
                          {result.explainable_ai.local_contributions.map((entry) => (
                            <Cell
                              key={entry.feature}
                              fill={entry.local_prob_contribution >= 0 ? "#00E5A0" : "#FF4757"}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div>
                  <h4 className="text-xs font-bold uppercase tracking-wider opacity-75 mb-2">
                    Global Classifier Importance (Test Permutation ROC-AUC)
                  </h4>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={result.explainable_ai.global_importance} layout="vertical">
                        <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                        <XAxis type="number" tick={{ fontSize: 10 }} />
                        <YAxis type="category" dataKey="feature" width={105} tick={{ fontSize: 10 }} />
                        <Tooltip />
                        <Bar dataKey="importance" name="Global ROC-AUC Importance" fill="#00E5FF" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </GlassCard>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
