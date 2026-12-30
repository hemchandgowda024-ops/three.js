import { useEffect, useMemo, useState } from "react";
import {
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import { analyzeWaterSample } from "../api.js";
import { GlassCard, MandatoryDisclaimer, PriorityBadge } from "../components/UiPrimitives.jsx";
import WaterDigitalTwin3D, {
  buildTwinTelemetryNodes,
  formatMetricValue,
  formatOrdinal,
  resolveScreeningColor,
} from "../visualizations/WaterDigitalTwin3D.tsx";
import WaterDna3D from "../visualizations/WaterDna3D.tsx";
import { FEATURE_DESCRIPTIONS } from "./AnalyzerPage.jsx";

export default function DigitalTwinPage({
  presetsMeta,
  summary,
  sharedSample,
  onSyncSharedSample,
  onNavigatePage,
  reducedMotion = false,
  force2D = false,
}) {
  const features = presetsMeta?.feature_names || [];
  const specs = presetsMeta?.feature_specs || {};
  const refDna = presetsMeta?.reference_dna || {};
  const stats = useMemo(
    () => summary?.descriptive_stats?.reduce((acc, r) => ({ ...acc, [r.feature]: r }), {}) || {},
    [summary]
  );

  const [sampleVals, setSampleVals] = useState(() => {
    const init = {};
    features.forEach((f) => {
      init[f] = sharedSample?.[f] ?? String(specs[f]?.default ?? 0);
    });
    return init;
  });
  const [twinResult, setTwinResult] = useState(null);
  const [selectedFeature, setSelectedFeature] = useState(features[0] || "ph");

  // Water DNA layer toggles + 3D vs 2D toggle
  const [dnaViewMode, setDnaViewMode] = useState("3d");
  const [showMedian, setShowMedian] = useState(true);
  const [showPotable, setShowPotable] = useState(true);
  const [showNonPotable, setShowNonPotable] = useState(false);
  const [showCluster, setShowCluster] = useState(true);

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
      try {
        const res = await analyzeWaterSample(toNumericObj(sampleVals), {
          saveToHistory: false,
          sourceTag: "digital_twin",
        });
        if (res.valid) setTwinResult(res);
      } catch {
        // Keep last valid state on transient slider drag
      }
    }, 180);
    return () => clearTimeout(timer);
  }, [sampleVals]); // eslint-disable-line react-hooks/exhaustive-deps

  function handleTwinChange(feat, val) {
    setSelectedFeature(feat);
    const next = { ...sampleVals, [feat]: val };
    setSampleVals(next);
    onSyncSharedSample(next);
  }

  const telemetryNodes = useMemo(
    () =>
      buildTwinTelemetryNodes(
        features,
        specs,
        stats,
        sampleVals,
        twinResult?.water_dna || [],
        twinResult?.explainable_ai?.local_contributions || [],
        FEATURE_DESCRIPTIONS
      ),
    [features, specs, stats, sampleVals, twinResult]
  );

  const activeNode = telemetryNodes.find((n) => n.feature === selectedFeature) || telemetryNodes[0];

  const dropletColor = resolveScreeningColor(
    twinResult?.laboratory_priority?.level,
    twinResult?.anomaly?.is_anomaly,
    Boolean(twinResult?.valid)
  );
  const prob = twinResult?.classification?.potable_probability ?? 0.5;
  const cid = twinResult?.clustering?.cluster_id;
  const clusterProfileNorm = cid !== undefined && cid !== null ? refDna.clusters?.[String(cid)] || {} : {};

  const currentMap = useMemo(() => {
    const m = {};
    (twinResult?.water_dna || []).forEach((d) => {
      m[d.feature] = d.normalized_0_100;
    });
    return m;
  }, [twinResult]);

  const dnaLayers = useMemo(() => {
    const arr = [
      { key: "Current", label: "Current Sample", color: "#00E5FF", elevation: 0.42, opacity: 0.34, values: currentMap },
    ];
    if (showMedian) {
      arr.push({ key: "Median", label: "Dataset Median", color: "#94A3B8", elevation: 0.0, opacity: 0.14, values: refDna.dataset_median || {} });
    }
    if (showPotable) {
      arr.push({ key: "Potable", label: "Potable Profile", color: "#00E5A0", elevation: 0.24, opacity: 0.16, values: refDna.potable_profile || {} });
    }
    if (showNonPotable) {
      arr.push({ key: "NonPotable", label: "Non-Potable Profile", color: "#FF4757", elevation: 0.12, opacity: 0.16, values: refDna.non_potable_profile || {} });
    }
    if (showCluster) {
      arr.push({ key: "Cluster", label: "Assigned Cluster", color: "#FFB020", elevation: 0.32, opacity: 0.18, values: clusterProfileNorm });
    }
    return arr;
  }, [currentMap, showMedian, showPotable, showNonPotable, showCluster, refDna, clusterProfileNorm]);

  const radarData = (twinResult?.water_dna || []).map((d) => ({
    feature: d.feature,
    Current: d.normalized_0_100,
    Median: refDna.dataset_median?.[d.feature] ?? 50,
    Potable: refDna.potable_profile?.[d.feature] ?? 50,
    NonPotable: refDna.non_potable_profile?.[d.feature] ?? 50,
    Cluster: clusterProfileNorm[d.feature] ?? 50,
  }));

  const fallback2DRadar = (
    <div className="h-[400px] p-2">
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart data={radarData}>
          <PolarGrid strokeOpacity={0.25} />
          <PolarAngleAxis dataKey="feature" tick={{ fontSize: 11 }} />
          <PolarRadiusAxis domain={[0, 100]} tick={{ fontSize: 9 }} />
          <Radar name="Current Sample" dataKey="Current" stroke="#00E5FF" fill="#00E5FF" fillOpacity={0.32} />
          {showMedian && <Radar name="Dataset Median" dataKey="Median" stroke="#94A3B8" fill="#94A3B8" fillOpacity={0.14} />}
          {showPotable && <Radar name="Potable Profile" dataKey="Potable" stroke="#00E5A0" fill="#00E5A0" fillOpacity={0.14} />}
          {showNonPotable && <Radar name="Non-Potable Profile" dataKey="NonPotable" stroke="#FF4757" fill="#FF4757" fillOpacity={0.14} />}
          {showCluster && <Radar name="Cluster Centroid" dataKey="Cluster" stroke="#FFB020" fill="#FFB020" fillOpacity={0.16} />}
          <Legend />
          <Tooltip />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 px-4 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2">
        <span>
          <strong>Statistical Digital Twin:</strong> Interactive statistical parameter visualization across historical records — not a physical molecular simulation or drinking-water safety guarantee.
        </span>
        {onNavigatePage && (
          <button
            type="button"
            onClick={() => onNavigatePage("whatif")}
            className="text-[#00E5FF] font-semibold hover:underline cursor-pointer"
          >
            Open Side-by-Side 3D What-If Simulation →
          </button>
        )}
      </div>

      {/* Signature 3D Water Digital Twin */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-xl font-bold">3D Water Digital Twin — 9-Node Orbital Telemetry</h2>
            <p className="text-xs opacity-75">
              Drag to orbit, scroll to zoom, and click or hover any of the 9 holographic parameter nodes to inspect live statistical telemetry.
            </p>
          </div>
          {twinResult?.valid && <PriorityBadge level={twinResult.laboratory_priority.level} />}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left 3D Scene (7 cols) */}
          <div className="lg:col-span-7 space-y-3">
            <WaterDigitalTwin3D
              mode="full"
              accentHex={dropletColor}
              nodes={telemetryNodes}
              selectedFeature={selectedFeature}
              onSelectFeature={setSelectedFeature}
              reducedMotion={reducedMotion}
              force2D={force2D}
              heightClass="h-[440px]"
              label={twinResult?.valid ? `${(prob * 100).toFixed(1)}% P(Potable=1)` : "Water Digital Twin"}
              sublabel={
                twinResult?.valid
                  ? `${twinResult.classification.label_text} • ${twinResult.anomaly.flag_text} • Cluster ${twinResult.clustering.cluster_id}`
                  : "Computing statistical twin..."
              }
            />

            {/* Color Legend (Never guarantees safety) */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] px-1">
              <div className="flex flex-wrap items-center gap-3">
                <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[#00E5FF]" /> Neutral / Baseline</span>
                <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[#00E5A0]" /> No Anomaly Detected (Routine)</span>
                <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[#FFB020]" /> Review Recommended</span>
                <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[#FF4757]" /> Anomaly / High Priority</span>
              </div>
              <span className="opacity-65">Colors indicate screening status only</span>
            </div>
          </div>

          {/* Right Node Inspector + 9 Parameter Sliders (5 cols) */}
          <div className="lg:col-span-5 space-y-3">
            {activeNode && (
              <div className="rounded-2xl border border-[#00E5FF]/40 bg-[#071B2E]/75 p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-[#38BDF8] font-bold">
                      Selected Holographic Node
                    </div>
                    <div className="font-display text-lg font-bold text-[#F8FAFC]">
                      {activeNode.label} <span className="text-xs font-mono opacity-65">({activeNode.feature})</span>
                    </div>
                  </div>
                  <div className="text-right font-mono">
                    <div className="text-lg font-bold text-[#00E5FF]">
                      {formatMetricValue(activeNode.value, activeNode.feature)}
                    </div>
                    <div className="text-[10px] opacity-75">{activeNode.unit}</div>
                  </div>
                </div>

                <p className="text-xs opacity-80 m-0">{activeNode.description}</p>

                <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-600/30 text-xs">
                  <div>
                    <span className="opacity-65 block text-[10px]">Dataset Avg</span>
                    <strong className="font-mono">{activeNode.datasetMean.toFixed(2)}</strong>
                  </div>
                  <div>
                    <span className="opacity-65 block text-[10px]">Percentile</span>
                    <strong className="font-mono text-[#38BDF8]">{formatOrdinal(activeNode.percentile)}</strong>
                  </div>
                  <div>
                    <span className="opacity-65 block text-[10px]">Model Shift</span>
                    <strong className="font-mono text-[#00E5A0]">
                      {activeNode.modelContribution !== null
                        ? `${activeNode.modelContribution >= 0 ? "+" : ""}${activeNode.modelContribution}`
                        : "-"}
                    </strong>
                  </div>
                </div>
              </div>
            )}

            <div className="space-y-2 max-h-[340px] overflow-y-auto pr-1">
              {features.map((f) => {
                const st = stats[f] || { min: 0, max: 100, median: 50 };
                const val = Number(sampleVals[f] || st.median);
                const step = st.max > 1000 ? 50 : st.max > 100 ? 1 : 0.05;
                const node = telemetryNodes.find((n) => n.feature === f);
                const active = selectedFeature === f;
                return (
                  <div
                    key={f}
                    onClick={() => setSelectedFeature(f)}
                    className={`rounded-xl border p-2.5 transition cursor-pointer ${
                      active
                        ? "border-[#00E5FF]/55 bg-[#00E5FF]/10"
                        : node?.isTail
                        ? "border-[#FF4757]/50 bg-[#FF4757]/10"
                        : "border-slate-500/20 bg-slate-900/25"
                    }`}
                  >
                    <div className="flex justify-between text-xs font-semibold">
                      <span>{specs[f]?.label || f}</span>
                      <span className="font-mono" style={{ color: node?.isTail ? "#FF4757" : "#00E5FF" }}>
                        {val.toFixed(2)} ({node ? `${formatOrdinal(node.percentile)} %ile` : "-"})
                      </span>
                    </div>
                    <input
                      type="range"
                      min={st.min}
                      max={st.max}
                      step={step}
                      value={Math.max(st.min, Math.min(st.max, val))}
                      onChange={(e) => handleTwinChange(f, e.target.value)}
                      className="w-full mt-1"
                    />
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </GlassCard>

      {/* Section 6: 3D Water DNA Fingerprint + 2D Toggle */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-lg font-bold">3D Water DNA Fingerprint (9-Axis Statistical Radar)</h3>
            <p className="text-xs opacity-75">{refDna.normalization_note}</p>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <div className="flex items-center rounded-xl border border-slate-500/30 p-0.5 font-semibold">
              <button
                type="button"
                onClick={() => setDnaViewMode("3d")}
                className={`px-3 py-1 rounded-lg cursor-pointer ${
                  dnaViewMode === "3d" ? "bg-[#00E5FF] text-[#030712] font-bold" : "opacity-75"
                }`}
              >
                3D Holographic
              </button>
              <button
                type="button"
                onClick={() => setDnaViewMode("2d")}
                className={`px-3 py-1 rounded-lg cursor-pointer ${
                  dnaViewMode === "2d" ? "bg-[#00E5FF] text-[#030712] font-bold" : "opacity-75"
                }`}
              >
                2D Scientific
              </button>
            </div>

            <div className="flex flex-wrap gap-3">
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={showMedian} onChange={(e) => setShowMedian(e.target.checked)} /> Median
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={showPotable} onChange={(e) => setShowPotable(e.target.checked)} /> Potable
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={showNonPotable} onChange={(e) => setShowNonPotable(e.target.checked)} /> Non-Potable
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={showCluster} onChange={(e) => setShowCluster(e.target.checked)} /> Cluster
              </label>
            </div>
          </div>
        </div>

        {dnaViewMode === "3d" ? (
          <WaterDna3D
            features={features}
            layers={dnaLayers}
            reducedMotion={reducedMotion}
            force2D={force2D}
            fallback2D={fallback2DRadar}
          />
        ) : (
          fallback2DRadar
        )}
      </GlassCard>
    </div>
  );
}
