import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Radar } from "lucide-react";
import { getAnomaly3D } from "../api.js";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";
import { AnomalyRadar3D } from "../visualizations/MlLabScenes3D.tsx";

export default function AnomalyRadarPage({
  evaluations,
  presetsMeta,
  onInspectPresetById,
  reducedMotion = false,
  force2D = false,
}) {
  const m2 = evaluations?.member2 || {};
  const anom = m2.anomaly_detection || {};
  const breakdown = anom.agreement_breakdown_on_test || {};
  const scatterPts = anom.test_scatter_sample || [];
  const flaggedRows = anom.flagged_anomalies_table || [];

  const [space3D, setSpace3D] = useState(null);
  const [selectedPt, setSelectedPt] = useState(null);

  useEffect(() => {
    getAnomaly3D()
      .then((data) => {
        setSpace3D(data);
        const firstAnom = (data.points || []).find((p) => p.is_anomaly) || data.points?.[0];
        if (firstAnom) setSelectedPt(firstAnom);
      })
      .catch(() => {});
  }, []);

  const fallback2D = (
    <div className="h-[380px] p-2">
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart>
          <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
          <XAxis dataKey="potable_prob" name="P(Potable)" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
          <YAxis dataKey="anomaly_score" name="Anomaly Score" type="number" tick={{ fontSize: 10 }} />
          <ReferenceLine x={m2.decision_threshold || 0.49} stroke="#FFB020" strokeDasharray="4 4" />
          <ReferenceLine y={0} stroke="#FF4757" strokeDasharray="4 4" />
          <Tooltip cursor={{ strokeDasharray: "3 3" }} />
          <Scatter name="Test Samples" data={scatterPts}>
            {scatterPts.map((pt) => (
              <Cell key={pt.sample_id} fill={pt.is_anomaly ? "#FF4757" : "#00E5FF"} fillOpacity={0.8} />
            ))}
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <GlassCard>
          <div className="text-xs opacity-70">Potable + Normal (Agree)</div>
          <div className="font-mono text-2xl font-bold text-[#00E5A0] mt-1">{breakdown.potable_and_normal || 0}</div>
        </GlassCard>
        <GlassCard>
          <div className="text-xs opacity-70">Potable + Anomaly (Disagree)</div>
          <div className="font-mono text-2xl font-bold text-[#FFB020] mt-1">{breakdown.potable_and_anomaly_disagreement || 0}</div>
        </GlassCard>
        <GlassCard>
          <div className="text-xs opacity-70">Non-Potable + Normal (Disagree)</div>
          <div className="font-mono text-2xl font-bold text-[#00E5FF] mt-1">{breakdown.not_potable_and_normal_disagreement || 0}</div>
        </GlassCard>
        <GlassCard>
          <div className="text-xs opacity-70">Non-Potable + Anomaly (Agree)</div>
          <div className="font-mono text-2xl font-bold text-[#FF4757] mt-1">{breakdown.not_potable_and_anomaly || 0}</div>
        </GlassCard>
      </div>

      {/* 3D Holographic Anomaly Radar */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <Radar className="w-5 h-5 text-[#00E5FF]" /> 3D Holographic Anomaly Radar (PCA Feature Space)
            </h2>
            <p className="text-xs opacity-75">
              {space3D?.space_notice || "Statistical PCA feature space — not a geographical map."} Click any glowing sample particle to inspect measurements and Isolation Forest score.
            </p>
          </div>
          {space3D && (
            <span className="rounded-full border border-red-500/40 bg-red-500/10 px-3 py-1 text-xs font-mono text-[#FF4757]">
              {space3D.anomaly_count} / {space3D.total_points} Test Anomalies
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-8">
            <AnomalyRadar3D
              points={space3D?.points || []}
              selectedId={selectedPt?.sample_id ?? null}
              onSelectSample={setSelectedPt}
              reducedMotion={reducedMotion}
              force2D={force2D}
              fallback2D={fallback2D}
            />
          </div>

          {/* Selected Sample Inspector */}
          <div className="lg:col-span-4 space-y-3">
            {selectedPt ? (
              <div className="rounded-2xl border border-cyan-500/35 bg-[#071B2E]/75 p-4 space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-base font-bold text-[#00E5FF]">Test Sample #{selectedPt.sample_id}</span>
                  <span className={`px-2 py-0.5 rounded-full font-bold ${selectedPt.is_anomaly ? "bg-red-500/20 text-[#FF4757]" : "bg-emerald-500/20 text-[#00E5A0]"}`}>
                    {selectedPt.is_anomaly ? "ANOMALY" : "Normal"}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div className="rounded-lg border border-slate-600/30 p-2">
                    <span className="font-sans opacity-65 block text-[10px]">Anomaly Score</span>
                    <strong className={selectedPt.is_anomaly ? "text-[#FF4757]" : "text-[#00E5A0]"}>{selectedPt.anomaly_score}</strong>
                  </div>
                  <div className="rounded-lg border border-slate-600/30 p-2">
                    <span className="font-sans opacity-65 block text-[10px]">P(Potable=1)</span>
                    <strong>{(selectedPt.potable_prob * 100).toFixed(1)}%</strong>
                  </div>
                </div>

                <div className="text-[11px] opacity-85">
                  Top Driver: <strong>{selectedPt.top_deviation_feature}</strong> ({selectedPt.top_deviation_z >= 0 ? "+" : ""}
                  {selectedPt.top_deviation_z}σ)
                </div>

                <div className="grid grid-cols-3 gap-1.5 font-mono text-[10.5px] max-h-44 overflow-y-auto">
                  {Object.entries(selectedPt.features || {}).map(([k, v]) => (
                    <div key={k} className="rounded border border-slate-700/40 p-1.5">
                      <span className="font-sans opacity-60 block truncate">{k}</span>
                      <span>{v === null ? "NaN" : v}</span>
                    </div>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => onInspectPresetById(selectedPt.sample_id)}
                  className="w-full rounded-xl bg-[#00E5FF] text-[#030712] py-2 font-bold hover:brightness-110 cursor-pointer"
                >
                  Open in Water Sample Analyzer →
                </button>
              </div>
            ) : (
              <div className="rounded-2xl border border-slate-500/20 p-6 text-center text-xs opacity-70">
                Loading 3D PCA coordinates...
              </div>
            )}
          </div>
        </div>
      </GlassCard>

      {/* Classification vs Anomaly Disagreement Analysis */}
      <GlassCard>
        <h3 className="text-lg font-bold mb-2">Why Classification &amp; Isolation Forest Disagree</h3>
        <p className="text-sm opacity-90 leading-relaxed">{anom.why_they_disagree}</p>
      </GlassCard>

      {/* 2D Scatter & Flagged Anomalies Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard>
          <h3 className="font-bold text-base mb-1">Anomaly Score vs Classifier Probability (2D View)</h3>
          <p className="text-xs opacity-70 mb-3">
            Points below <code>0.0</code> are Isolation Forest outliers; vertical line shows cutoff <code>{m2.decision_threshold}</code>.
          </p>
          {fallback2D}
        </GlassCard>

        <GlassCard>
          <h3 className="font-bold text-base mb-1">Flagged Unseen Anomalies ({flaggedRows.length} records)</h3>
          <p className="text-xs opacity-70 mb-3">Sorted from most unusual (lowest score). Click a row to highlight in 3D.</p>
          <div className="overflow-x-auto max-h-96">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-500/20 opacity-75">
                  <th className="py-2 text-left">Test ID</th>
                  <th className="py-2 text-left">Score</th>
                  <th className="py-2 text-left">Class</th>
                  <th className="py-2 text-left">Top Driver</th>
                  <th className="py-2 text-left">Action</th>
                </tr>
              </thead>
              <tbody>
                {flaggedRows.map((row) => (
                  <tr
                    key={row.sample_id}
                    onClick={() => {
                      const match = (space3D?.points || []).find((p) => p.sample_id === row.sample_id);
                      if (match) setSelectedPt(match);
                    }}
                    className={`border-b border-slate-500/10 cursor-pointer hover:bg-cyan-500/10 ${
                      selectedPt?.sample_id === row.sample_id ? "bg-cyan-500/15" : ""
                    }`}
                  >
                    <td className="py-2 font-mono font-bold">#{row.sample_id}</td>
                    <td className="py-2 font-mono text-[#FF4757]">{row.anomaly_score}</td>
                    <td className="py-2">{row.predicted_class === 1 ? "Potable (1)" : "Non-Potable (0)"}</td>
                    <td className="py-2">
                      {row.top_deviation_feature} ({row.top_deviation_z >= 0 ? "+" : ""}{row.top_deviation_z}σ)
                    </td>
                    <td className="py-2">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onInspectPresetById(row.sample_id);
                        }}
                        className="text-[#00E5FF] hover:underline font-semibold cursor-pointer"
                      >
                        Analyze →
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
