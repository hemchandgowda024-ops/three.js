import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RefreshCw, SlidersHorizontal } from "lucide-react";
import { runWhatIfSimulation } from "../api.js";
import { GlassCard, MandatoryDisclaimer, PriorityBadge } from "../components/UiPrimitives.jsx";
import { DualDropletWhatIf3D } from "../visualizations/MlLabScenes3D.tsx";
import { resolveScreeningColor } from "../visualizations/WaterDigitalTwin3D.tsx";

export default function WhatIfPage({
  presetsMeta,
  summary,
  sharedSample,
  onSyncSharedSample,
  reducedMotion = false,
  force2D = false,
}) {
  const features = presetsMeta?.feature_names || [];
  const specs = presetsMeta?.feature_specs || {};
  const presets = presetsMeta?.presets || {};
  const presetKeys = Object.keys(presets);
  const stats = summary?.descriptive_stats?.reduce((acc, r) => ({ ...acc, [r.feature]: r }), {}) || {};

  const [baselineVals, setBaselineVals] = useState(() => {
    const init = {};
    features.forEach((f) => {
      init[f] = sharedSample?.[f] ?? String(specs[f]?.default ?? 0);
    });
    return init;
  });
  const [modifiedVals, setModifiedVals] = useState(() => ({ ...baselineVals }));
  const [sweepFeat, setSweepFeat] = useState("ph");
  const [whatIfResult, setWhatIfResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const toNumericObj = (obj) => {
    const out = {};
    features.forEach((f) => {
      const s = (obj[f] ?? "").toString().trim();
      out[f] = s === "" ? null : Number(s);
    });
    return out;
  };

  useEffect(() => {
    if (!features.length) return;
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await runWhatIfSimulation(toNumericObj(baselineVals), toNumericObj(modifiedVals), sweepFeat);
        if (res.valid) setWhatIfResult(res);
      } catch {
        // Ignore transient invalid edits
      } finally {
        setLoading(false);
      }
    }, 220);
    return () => clearTimeout(timer);
  }, [baselineVals, modifiedVals, sweepFeat]); // eslint-disable-line react-hooks/exhaustive-deps

  function loadPreset(key) {
    const chosen = presets[key];
    if (!chosen) return;
    const next = {};
    features.forEach((f) => {
      next[f] = chosen[f] === null || chosen[f] === undefined ? "" : String(chosen[f]);
    });
    setBaselineVals(next);
    setModifiedVals(next);
    onSyncSharedSample(next);
  }

  const baseOut = whatIfResult?.baseline;
  const modOut = whatIfResult?.modified;

  const leftColor = resolveScreeningColor(baseOut?.laboratory_priority?.level, baseOut?.anomaly?.is_anomaly, Boolean(baseOut));
  const rightColor = resolveScreeningColor(modOut?.laboratory_priority?.level, modOut?.anomaly?.is_anomaly, Boolean(modOut));

  const whatIfRadarData =
    whatIfResult?.valid
      ? whatIfResult.baseline.water_dna.map((b, i) => ({
          feature: b.feature,
          Original: b.normalized_0_100,
          Modified: whatIfResult.modified.water_dna[i]?.normalized_0_100 ?? 50,
        }))
      : [];

  const contribDeltaData =
    whatIfResult?.valid
      ? features.map((f) => {
          const bItem = baseOut.explainable_ai?.local_contributions?.find((c) => c.feature === f);
          const mItem = modOut.explainable_ai?.local_contributions?.find((c) => c.feature === f);
          const delta = Number(((mItem?.local_prob_contribution || 0) - (bItem?.local_prob_contribution || 0)).toFixed(4));
          return { feature: f, delta };
        })
      : [];

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
        <span>
          <strong>Hypothetical Model Simulation Only:</strong> Adjusting chemical sliders simulates model sensitivity and is <strong>not</strong> a water treatment recommendation.
        </span>
        <div className="flex items-center gap-2">
          <select
            onChange={(e) => loadPreset(e.target.value)}
            className="themed-input rounded-lg px-2.5 py-1 text-xs"
            defaultValue=""
          >
            <option value="" disabled>Load Preset Sample...</option>
            {presetKeys.map((k) => (
              <option key={k} value={k}>{k}</option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => setModifiedVals({ ...baselineVals })}
            className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1 font-semibold text-[#00E5FF] flex items-center gap-1 cursor-pointer"
          >
            <RefreshCw className="w-3 h-3" /> Sync Original → Modified
          </button>
        </div>
      </div>

      {/* Side-by-Side 3D Dual Droplet Showcase */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <SlidersHorizontal className="w-5 h-5 text-[#00E5FF]" /> 3D What-If Simulation Lab
            </h2>
            <p className="text-xs opacity-75">
              Left droplet: Original sample • Right droplet: Hypothetically modified sample • Live FastAPI recalculation
            </p>
          </div>
          {loading && <span className="text-xs font-mono text-[#00E5FF]">Recalculating backend predictions...</span>}
        </div>

        <DualDropletWhatIf3D
          leftColor={leftColor}
          rightColor={rightColor}
          leftLabel={baseOut ? `P=${(baseOut.classification.potable_probability * 100).toFixed(1)}%` : "..."}
          rightLabel={modOut ? `P=${(modOut.classification.potable_probability * 100).toFixed(1)}%` : "..."}
          reducedMotion={reducedMotion}
          force2D={force2D}
          fallback2D={
            <div className="h-[280px] flex items-center justify-around text-xs font-mono">
              <div className="text-center">
                <div className="w-24 h-24 rounded-full border-4 mx-auto mb-2" style={{ borderColor: leftColor }} />
                Original: {baseOut ? `${(baseOut.classification.potable_probability * 100).toFixed(1)}%` : "-"}
              </div>
              <div className="text-center">
                <div className="w-24 h-24 rounded-full border-4 mx-auto mb-2" style={{ borderColor: rightColor }} />
                Modified: {modOut ? `${(modOut.classification.potable_probability * 100).toFixed(1)}%` : "-"}
              </div>
            </div>
          }
        />

        {/* Comparison Telemetry Deltas */}
        {whatIfResult?.valid && (
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 mt-4">
            <div className="rounded-xl border border-slate-500/20 p-3 text-xs">
              <span className="opacity-70 block">Predicted Potability</span>
              <div className="font-bold mt-1">
                {baseOut.classification.predicted_label} → <span className="text-[#00E5FF]">{modOut.classification.predicted_label}</span>
              </div>
              <div className="font-mono text-[11px] opacity-80">
                ΔP = {whatIfResult.deltas.potable_probability_delta >= 0 ? "+" : ""}
                {(whatIfResult.deltas.potable_probability_delta * 100).toFixed(2)}%
              </div>
            </div>

            <div className="rounded-xl border border-slate-500/20 p-3 text-xs">
              <span className="opacity-70 block">Anomaly Score</span>
              <div className="font-mono font-bold mt-1 text-[#FFB020]">
                {whatIfResult.deltas.anomaly_score_delta >= 0 ? "+" : ""}
                {whatIfResult.deltas.anomaly_score_delta?.toFixed(4)}
              </div>
              <div className="text-[11px] opacity-80">
                {baseOut.anomaly.is_anomaly ? "Anomaly" : "Normal"} → {modOut.anomaly.is_anomaly ? "Anomaly" : "Normal"}
              </div>
            </div>

            <div className="rounded-xl border border-slate-500/20 p-3 text-xs">
              <span className="opacity-70 block">Cluster Assignment</span>
              <div className="font-mono font-bold mt-1 text-[#00E5A0]">
                C{baseOut.clustering.cluster_id} → C{modOut.clustering.cluster_id}
              </div>
              <div className="text-[11px] opacity-75">
                {whatIfResult.deltas.cluster_changed ? "Profile shifted" : "Same cluster"}
              </div>
            </div>

            <div className="rounded-xl border border-slate-500/20 p-3 text-xs">
              <span className="opacity-70 block">Regression pH Estimate</span>
              <div className="font-mono font-bold mt-1 text-[#38BDF8]">
                {baseOut.regression.predicted_value?.toFixed(2)} → {modOut.regression.predicted_value?.toFixed(2)}
              </div>
              <div className="text-[11px] opacity-75">
                Δ = {(modOut.regression.predicted_value - baseOut.regression.predicted_value).toFixed(3)}
              </div>
            </div>

            <div className="rounded-xl border border-slate-500/20 p-3 text-xs">
              <span className="opacity-70 block mb-1">Review Priority</span>
              <PriorityBadge level={modOut.laboratory_priority.level} />
            </div>
          </div>
        )}
      </GlassCard>

      {/* Parameter Sliders for Modified Sample */}
      <GlassCard>
        <h3 className="font-bold text-base mb-3">Hypothetical Parameter Perturbation Controls</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {features.map((f) => {
            const st = stats[f] || { min: 0, max: 100, median: 50 };
            const baseVal = Number(baselineVals[f] || st.median);
            const modVal = Number(modifiedVals[f] || st.median);
            const step = st.max > 1000 ? 50 : st.max > 100 ? 1 : 0.05;
            const diff = modVal - baseVal;

            return (
              <div key={f} className="rounded-xl border border-slate-500/20 p-3 bg-slate-900/25 space-y-1.5">
                <div className="flex justify-between text-xs font-semibold">
                  <span>{specs[f]?.label || f}</span>
                  <span className="font-mono">
                    <span className="opacity-60">{baseVal.toFixed(1)}</span> →{" "}
                    <span className="text-[#00E5FF]">{modVal.toFixed(2)}</span>
                    {Math.abs(diff) > 1e-4 && (
                      <span className={`ml-1 ${diff > 0 ? "text-[#00E5A0]" : "text-[#FFB020]"}`}>
                        ({diff > 0 ? "+" : ""}{diff.toFixed(1)})
                      </span>
                    )}
                  </span>
                </div>
                <input
                  type="range"
                  min={st.min}
                  max={st.max}
                  step={step}
                  value={Math.max(st.min, Math.min(st.max, modVal))}
                  onChange={(e) => setModifiedVals((prev) => ({ ...prev, [f]: e.target.value }))}
                  className="w-full"
                />
              </div>
            );
          })}
        </div>
      </GlassCard>

      {/* Sensitivity Charts & Parameter Contributions */}
      {whatIfResult?.valid && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <GlassCard>
            <h4 className="text-xs font-bold uppercase opacity-75 mb-2">Water DNA Overlay (Original vs Modified)</h4>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={whatIfRadarData}>
                  <PolarGrid strokeOpacity={0.25} />
                  <PolarAngleAxis dataKey="feature" tick={{ fontSize: 10 }} />
                  <PolarRadiusAxis domain={[0, 100]} tick={false} />
                  <Radar name="Original" dataKey="Original" stroke="#94A3B8" fill="#94A3B8" fillOpacity={0.2} />
                  <Radar name="Modified" dataKey="Modified" stroke="#00E5FF" fill="#00E5FF" fillOpacity={0.35} />
                  <Legend />
                  <Tooltip />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </GlassCard>

          <GlassCard>
            <div className="flex items-center justify-between gap-2 mb-2">
              <h4 className="text-xs font-bold uppercase opacity-75">1D Sensitivity Sweep</h4>
              <select
                value={sweepFeat}
                onChange={(e) => setSweepFeat(e.target.value)}
                className="themed-input rounded-lg px-2 py-1 text-xs"
              >
                {features.map((f) => (
                  <option key={f} value={f}>{f}</option>
                ))}
              </select>
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={whatIfResult.sensitivity_curve}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                  <XAxis dataKey="value" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <ReferenceLine y={whatIfResult.threshold_used} stroke="#FFB020" strokeDasharray="4 4" />
                  <Tooltip />
                  <Line type="monotone" dataKey="potable_probability" name="P(Potable=1)" stroke="#00E5FF" strokeWidth={2.4} dot={{ r: 2.5 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </GlassCard>

          <GlassCard>
            <h4 className="text-xs font-bold uppercase opacity-75 mb-2">Change in Parameter Contributions</h4>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={contribDeltaData} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" width={95} tick={{ fontSize: 10 }} />
                  <ReferenceLine x={0} stroke="#94a3b8" />
                  <Tooltip />
                  <Bar dataKey="delta" name="Δ Contribution">
                    {contribDeltaData.map((entry) => (
                      <Cell key={entry.feature} fill={entry.delta >= 0 ? "#00E5A0" : "#FF4757"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </GlassCard>
        </div>
      )}
    </div>
  );
}
