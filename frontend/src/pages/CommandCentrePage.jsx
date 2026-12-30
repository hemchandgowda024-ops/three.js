import { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Database,
  Droplets,
  FlaskConical,
  Layers,
  ShieldAlert,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AnimatedCounter, CorrelationHeatmap, GlassCard, PriorityBadge } from "../components/UiPrimitives.jsx";
import WaterDigitalTwin3D, { buildTwinTelemetryNodes } from "../visualizations/WaterDigitalTwin3D.tsx";

export default function CommandCentrePage({
  summary,
  evaluations,
  health,
  history,
  presetsMeta,
  interfaceMode = "research",
  reducedMotion = false,
  force2D = false,
  onNavigatePage,
}) {
  const features = Object.keys(summary?.histograms || {});
  const [distFeat, setDistFeat] = useState(features[0] || "ph");

  const m2 = evaluations?.member2 || {};
  const m3 = evaluations?.member3 || {};
  const tm2 = m2.test_metrics_at_tuned_threshold || {};
  const potabilityDonut = [
    { name: "Non-Potable (0)", value: summary?.non_potable_count || 0, color: "#FF4757" },
    { name: "Potable (1)", value: summary?.potable_count || 0, color: "#00E5A0" },
  ];
  const clusterBars = Object.entries(m3.train_cluster_counts || {}).map(([cid, cnt]) => ({
    name: `Cluster ${cid}`,
    count: cnt,
  }));
  const anomQueue = (m2.anomaly_detection?.flagged_anomalies_table || []).slice(0, 7);
  const components = Object.entries(health?.components || {});
  const availableModelsCount =
    (evaluations?.member1?.comparison?.length || 0) +
    (m2.classifier_comparison?.length || 0) +
    2; // IsolationForest + KMeans

  const statsMap = useMemo(
    () => (summary?.descriptive_stats || []).reduce((acc, r) => ({ ...acc, [r.feature]: r }), {}),
    [summary]
  );

  const miniNodes = useMemo(() => {
    const fNames = presetsMeta?.feature_names || [];
    const specs = presetsMeta?.feature_specs || {};
    const defaults = Object.fromEntries(fNames.map((f) => [f, specs[f]?.default ?? statsMap[f]?.median ?? 0]));
    return buildTwinTelemetryNodes(fNames, specs, statsMap, defaults);
  }, [presetsMeta, statsMap]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-cyan-500/30 bg-[#071B2E]/65 backdrop-blur-xl px-4 py-2.5 text-xs">
        <span className="font-semibold text-[#00E5FF]">{summary?.source_notice}</span>
        <span className="opacity-75 font-mono">
          {interfaceMode === "intelligence" ? "Intelligence Mode" : "Research Mode"} • Seed = 42 • Verified Local Artifacts
        </span>
      </div>

      {/* Asymmetric 3D Bento Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        {/* Left Bento Column (4 cols): Dataset KPIs */}
        <div className="lg:col-span-4 grid grid-cols-2 gap-4">
          <GlassCard className="glass-specular flex flex-col justify-between">
            <div className="flex items-center justify-between text-xs opacity-75">
              <span>Total Samples</span>
              <Database className="w-4 h-4 text-[#00E5FF]" />
            </div>
            <div className="mt-3 font-mono text-2xl sm:text-3xl font-bold text-[#F8FAFC]">
              <AnimatedCounter value={summary?.shape?.rows || 0} />
            </div>
            <div className="text-[11px] opacity-65 mt-1">Historical CSV records</div>
          </GlassCard>

          <GlassCard className="glass-specular flex flex-col justify-between">
            <div className="flex items-center justify-between text-xs opacity-75">
              <span>Potable (1)</span>
              <Droplets className="w-4 h-4 text-[#00E5A0]" />
            </div>
            <div className="mt-3 font-mono text-2xl sm:text-3xl font-bold text-[#00E5A0]">
              <AnimatedCounter value={summary?.potable_count || 0} />
            </div>
            <div className="text-[11px] opacity-65 mt-1">{summary?.potable_pct}% of dataset</div>
          </GlassCard>

          <GlassCard className="glass-specular flex flex-col justify-between">
            <div className="flex items-center justify-between text-xs opacity-75">
              <span>Non-Potable (0)</span>
              <ShieldAlert className="w-4 h-4 text-[#FF4757]" />
            </div>
            <div className="mt-3 font-mono text-2xl sm:text-3xl font-bold text-[#FF4757]">
              <AnimatedCounter value={summary?.non_potable_count || 0} />
            </div>
            <div className="text-[11px] opacity-65 mt-1">{summary?.non_potable_pct}% of dataset</div>
          </GlassCard>

          <GlassCard className="glass-specular flex flex-col justify-between">
            <div className="flex items-center justify-between text-xs opacity-75">
              <span>Missing Rate</span>
              <AlertTriangle className="w-4 h-4 text-[#FFB020]" />
            </div>
            <div className="mt-3 font-mono text-2xl sm:text-3xl font-bold text-[#FFB020]">
              <AnimatedCounter value={summary?.missing_cells_pct || 0} decimals={2} suffix="%" />
            </div>
            <div className="text-[11px] opacity-65 mt-1">{summary?.incomplete_rows_count} rows w/ NaN</div>
          </GlassCard>
        </div>

        {/* Center Bento Showcase (4 cols): Miniature 3D Water Digital Twin */}
        <GlassCard className="lg:col-span-4 glass-specular flex flex-col justify-between p-4">
          <div className="flex items-center justify-between gap-2 mb-2">
            <div>
              <div className="text-[10px] font-bold uppercase tracking-widest text-[#00E5FF]">Central Digital Twin</div>
              <h3 className="font-display text-sm font-bold">Median Dataset Profile</h3>
            </div>
            <button
              type="button"
              onClick={() => onNavigatePage("twin")}
              className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-semibold text-[#00E5FF] hover:bg-cyan-500/20 cursor-pointer flex items-center gap-1"
            >
              Inspect 3D <ArrowRight className="w-3 h-3" />
            </button>
          </div>

          <WaterDigitalTwin3D
            mode="mini"
            accentHex="#00E5FF"
            nodes={miniNodes}
            reducedMotion={reducedMotion}
            force2D={force2D}
            showLabels={false}
            heightClass="h-56"
            label="9-Axis H₂O Twin"
            sublabel="Statistical benchmark model"
          />

          <div className="mt-2 flex items-center justify-between text-[11px] opacity-80">
            <span>Statistical visualization only</span>
            <button
              type="button"
              onClick={() => onNavigatePage("analyzer")}
              className="text-[#00E5A0] font-semibold hover:underline flex items-center gap-1 cursor-pointer"
            >
              <FlaskConical className="w-3 h-3" /> Analyze Sample
            </button>
          </div>
        </GlassCard>

        {/* Right Bento Column (4 cols): ML Performance, Anomalies & Clusters */}
        <div className="lg:col-span-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-4">
          <GlassCard className="glass-specular">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-xs opacity-75">Benchmarked ML Models</div>
                <div className="font-display text-lg font-bold text-[#00E5FF] mt-0.5">
                  <AnimatedCounter value={availableModelsCount} /> Pipelines
                </div>
              </div>
              <div className="text-right font-mono text-xs">
                <div className="text-[#00E5A0] font-bold">{m2.selected_classifier || "BaggingClassifier"}</div>
                <div className="opacity-75">
                  AUC {tm2.roc_auc?.toFixed(4)} • F1 {tm2.f1_macro?.toFixed(4)}
                </div>
              </div>
            </div>
          </GlassCard>

          <div className="grid grid-cols-2 gap-4">
            <GlassCard className="glass-specular">
              <div className="flex items-center justify-between text-xs opacity-75">
                <span>Anomalies</span>
                <Activity className="w-4 h-4 text-[#8B5CF6]" />
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-[#8B5CF6]">
                <AnimatedCounter value={summary?.anomalies_flagged_total || 0} />
              </div>
              <div className="text-[11px] opacity-65 mt-1">
                {summary?.anomalies_flagged_train} train / {summary?.anomalies_flagged_test} test
              </div>
            </GlassCard>

            <GlassCard className="glass-specular">
              <div className="flex items-center justify-between text-xs opacity-75">
                <span>Clusters</span>
                <Layers className="w-4 h-4 text-[#38BDF8]" />
              </div>
              <div className="mt-2 font-mono text-2xl font-bold text-[#38BDF8]">
                <AnimatedCounter value={clusterBars.length || 2} /> Groups
              </div>
              <div className="text-[11px] opacity-65 mt-1">
                Sil {m3.test_silhouette?.toFixed(4) || "0.0923"}
              </div>
            </GlassCard>
          </div>
        </div>
      </div>

      {/* ML Component Availability Lights */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-sm font-bold uppercase tracking-wider opacity-80">ML Pipeline Component Availability</h3>
          <span className="text-xs opacity-65">Pre-trained joblib pipelines loaded at startup</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {components.map(([key, info]) => (
            <div
              key={key}
              className={`flex items-center gap-2.5 rounded-xl border px-3 py-2.5 text-xs ${
                info.available ? "border-emerald-500/30 bg-emerald-500/10" : "border-red-500/30 bg-red-500/10"
              }`}
            >
              <CheckCircle2 className={`w-4 h-4 shrink-0 ${info.available ? "text-[#00E5A0]" : "text-[#FF4757]"}`} />
              <div className="min-w-0">
                <div className="font-semibold truncate">{info.label}</div>
                <div className="opacity-75 truncate">{info.available ? "Ready for inference" : info.message}</div>
              </div>
            </div>
          ))}
        </div>
      </GlassCard>

      {/* Primary Scientific Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <GlassCard>
          <h3 className="font-bold text-base mb-1">Potability Class Split</h3>
          <p className="text-xs opacity-70 mb-3">Target binary balance across 3,276 historical records</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={potabilityDonut} dataKey="value" nameKey="name" innerRadius={55} outerRadius={85} paddingAngle={3}>
                  {potabilityDonut.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="font-bold text-base">Parameter Distribution by Potability</h3>
              <p className="text-xs opacity-70">Histogram comparing Non-Potable (0) vs Potable (1) bins</p>
            </div>
            <select
              aria-label="Distribution feature selector"
              value={distFeat}
              onChange={(e) => setDistFeat(e.target.value)}
              className="themed-input rounded-lg px-3 py-1.5 text-xs font-semibold"
            >
              {features.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary?.histograms?.[distFeat] || []}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="non_potable" name="Non-Potable (0)" fill="#FF4757" radius={[3, 3, 0, 0]} />
                <Bar dataKey="potable" name="Potable (1)" fill="#00E5A0" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Missingness + Cluster Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard>
          <h3 className="font-bold text-base mb-1">Missing Values Breakdown</h3>
          <p className="text-xs opacity-70 mb-3">Missing percentage across the 9 features</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary?.per_feature_missing || []} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis type="number" tick={{ fontSize: 10 }} unit="%" />
                <YAxis type="category" dataKey="feature" width={105} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="missing_pct" name="Missing %" fill="#FFB020" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="font-bold text-base mb-1">Water Profile Cluster Distribution</h3>
          <p className="text-xs opacity-70 mb-3">{m3.selected_algorithm || "KMeans"} sample distribution on train set</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={clusterBars}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" name="Samples" fill="#00E5FF" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Research Mode exposes Correlation Matrix directly on Command Centre */}
      {interfaceMode === "research" && (
        <GlassCard>
          <h3 className="font-bold text-base mb-1">Pearson Correlation Matrix</h3>
          <p className="text-xs opacity-70 mb-3">Cross-parameter linear relationships across historical records</p>
          <CorrelationHeatmap matrix={summary?.correlation_matrix} />
        </GlassCard>
      )}

      {/* Queues & History */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard>
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="font-bold text-base">Anomaly Screening Queue</h3>
              <p className="text-xs opacity-70">Unseen holdout samples flagged by Isolation Forest</p>
            </div>
            <button
              type="button"
              onClick={() => onNavigatePage("anomaly")}
              className="text-xs font-semibold text-[#00E5FF] hover:underline cursor-pointer"
            >
              Open 3D Radar →
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-500/20 opacity-70">
                  <th className="py-2 text-left">Test ID</th>
                  <th className="py-2 text-left">P(Potable)</th>
                  <th className="py-2 text-left">Anom Score</th>
                  <th className="py-2 text-left">Top Driver</th>
                </tr>
              </thead>
              <tbody>
                {anomQueue.map((row) => (
                  <tr key={row.sample_id} className="border-b border-slate-500/10">
                    <td className="py-2 font-mono">#{row.sample_id}</td>
                    <td className="py-2 font-mono">{(row.potable_prob * 100).toFixed(1)}%</td>
                    <td className="py-2 text-[#FF4757] font-mono">{row.anomaly_score}</td>
                    <td className="py-2">
                      {row.top_deviation_feature} ({row.top_deviation_z >= 0 ? "+" : ""}{row.top_deviation_z}σ)
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </GlassCard>

        <GlassCard>
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="font-bold text-base">Recent Sample Analysis History</h3>
              <p className="text-xs opacity-70">Saved locally in SQLite (execution timestamps)</p>
            </div>
            <button
              type="button"
              onClick={() => onNavigatePage("history")}
              className="text-xs font-semibold text-[#00E5FF] hover:underline cursor-pointer"
            >
              All Reports →
            </button>
          </div>
          {history?.length ? (
            <div className="space-y-2">
              {history.slice(0, 6).map((item) => (
                <div key={item.sample_uid} className="flex items-center justify-between gap-2 rounded-xl border border-slate-500/20 px-3 py-2 text-xs">
                  <div>
                    <div className="font-mono font-bold text-[#00E5FF]">{item.sample_uid}</div>
                    <div className="opacity-65">{item.created_at_utc}</div>
                  </div>
                  <PriorityBadge level={item.priority_level} />
                </div>
              ))}
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-500/30 p-6 text-center text-xs opacity-75">
              No saved samples yet. Run an analysis in <strong>Water Sample Analyzer</strong> to log results into SQLite.
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
}
