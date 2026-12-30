import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Camera, Layers } from "lucide-react";
import { getClustering3D, projectSampleToPca } from "../api.js";
import { GlassCard, Interactive3DPca, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";
import { ClusteringSpace3D } from "../visualizations/MlLabScenes3D.tsx";

const CAMERA_PRESETS = {
  overview: [4.8, 3.4, 5.4],
  top: [0.01, 7.6, 0.01],
  side: [7.2, 0.6, 0.01],
  front: [0.01, 0.6, 7.2],
};

export default function ClusteringPage({
  evaluations,
  presetsMeta,
  sharedSample,
  reducedMotion = false,
  force2D = false,
}) {
  const m3 = evaluations?.member3 || {};
  const profiles = m3.cluster_profiles || {};
  const clusterIds = Object.keys(profiles);
  const [selectedCid, setSelectedCid] = useState(clusterIds[0] || "0");
  const [algorithm, setAlgorithm] = useState("kmeans");
  const [eps, setEps] = useState(1.8);
  const [cluster3D, setCluster3D] = useState(null);
  const [visibleClusters, setVisibleClusters] = useState({});
  const [cameraPreset, setCameraPreset] = useState(null);
  const [hoveredPt, setHoveredPt] = useState(null);
  const [userSamplePca, setUserSamplePca] = useState(null);

  const refClusters = presetsMeta?.reference_dna?.clusters || {};
  const features = presetsMeta?.feature_names || [];

  useEffect(() => {
    getClustering3D(eps)
      .then((data) => {
        setCluster3D(data);
      })
      .catch(() => {});
  }, [eps]);

  useEffect(() => {
    if (!sharedSample || !Object.keys(sharedSample).length) return;
    const payload = {};
    features.forEach((f) => {
      const s = (sharedSample[f] ?? "").toString().trim();
      payload[f] = s === "" ? null : Number(s);
    });
    projectSampleToPca(payload)
      .then((res) => {
        if (res.valid) setUserSamplePca(res.clustering_pca);
      })
      .catch(() => {});
  }, [sharedSample, features]);

  const availableIds = useMemo(() => {
    const pts = cluster3D?.points || [];
    const s = new Set();
    pts.forEach((p) => s.add(algorithm === "kmeans" ? p.kmeans_cluster : p.dbscan_cluster));
    return Array.from(s).sort((a, b) => a - b);
  }, [cluster3D, algorithm]);

  const findSil = (scaler, k) => {
    const row = (m3.kmeans_sweep || []).find((s) => s.scaler === scaler && s.k === k);
    return row ? Number(row.silhouette.toFixed(4)) : null;
  };

  const elbowData = (m3.kmeans_sweep || [])
    .filter((r) => r.scaler === "RobustScaler")
    .map((r) => ({
      k: r.k,
      inertia: Number(r.inertia.toFixed(1)),
      silhouette_robust: Number(r.silhouette.toFixed(4)),
      silhouette_minmax: findSil("MinMaxScaler", r.k),
      silhouette_std: findSil("StandardScaler", r.k),
    }));

  const radarData = features.map((f) => {
    const row = { feature: f };
    clusterIds.forEach((cid) => {
      row[`Cluster ${cid}`] = refClusters?.[cid]?.[f] ?? 50;
    });
    return row;
  });

  const colors = ["#00E5FF", "#00E5A0", "#8B5CF6", "#FFB020"];
  const activeProfile = profiles[selectedCid];

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      {/* Interactive 3D PCA Clustering Environment */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <Layers className="w-5 h-5 text-[#00E5FF]" /> 3D Water Profile Clustering (PCA Space)
            </h2>
            <p className="text-xs opacity-75">
              9 physicochemical features projected into 3 principal components (<code>Potability</code> strictly excluded).
              {cluster3D?.explained_variance_ratio && (
                <span className="font-mono ml-1">
                  PC1 {(cluster3D.explained_variance_ratio[0] * 100).toFixed(1)}%, PC2 {(cluster3D.explained_variance_ratio[1] * 100).toFixed(1)}%, PC3 {(cluster3D.explained_variance_ratio[2] * 100).toFixed(1)}%
                </span>
              )}
            </p>
          </div>
          <span className="rounded-full bg-cyan-500/15 border border-cyan-500/40 px-3 py-1 text-xs font-mono font-bold text-[#00E5FF]">
            {algorithm === "kmeans"
              ? `KMeans | Train Sil ${m3.train_silhouette?.toFixed(4)} | Test Sil ${m3.test_silhouette?.toFixed(4)}`
              : `DBSCAN (eps=${eps}) | Clusters=${cluster3D?.dbscan_summary?.clusters_found ?? "-"} | Noise=${cluster3D?.dbscan_summary?.noise_pct ?? "-"}%`}
          </span>
        </div>

        {/* Controls: Algorithm Toggle, DBSCAN eps, Visibility Toggles, Camera Presets */}
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setAlgorithm("kmeans")}
              className={`rounded-xl px-3 py-1.5 font-bold border cursor-pointer ${
                algorithm === "kmeans" ? "bg-[#00E5FF] text-[#030712] border-[#00E5FF]" : "border-slate-500/30"
              }`}
            >
              K-Means Clusters + Centroids
            </button>
            <button
              type="button"
              onClick={() => setAlgorithm("dbscan")}
              className={`rounded-xl px-3 py-1.5 font-bold border cursor-pointer ${
                algorithm === "dbscan" ? "bg-[#8B5CF6] text-white border-[#8B5CF6]" : "border-slate-500/30"
              }`}
            >
              DBSCAN + Noise Points
            </button>

            {algorithm === "dbscan" && (
              <select
                value={eps}
                onChange={(e) => setEps(Number(e.target.value))}
                className="themed-input rounded-lg px-2.5 py-1.5 font-mono"
              >
                {[1.5, 1.8, 2.1, 2.4].map((v) => (
                  <option key={v} value={v}>eps = {v}</option>
                ))}
              </select>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="opacity-70 flex items-center gap-1"><Camera className="w-3.5 h-3.5" /> Camera:</span>
            {Object.entries(CAMERA_PRESETS).map(([name, pos]) => (
              <button
                key={name}
                type="button"
                onClick={() => setCameraPreset(pos)}
                className="rounded-lg border border-slate-500/30 px-2.5 py-1 capitalize hover:bg-cyan-500/15 cursor-pointer"
              >
                {name}
              </button>
            ))}
          </div>
        </div>

        {/* Cluster Visibility Toggles */}
        <div className="flex flex-wrap items-center gap-3 mb-3 text-xs">
          <span className="opacity-75">Visibility:</span>
          {availableIds.map((cid) => (
            <label key={cid} className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={visibleClusters[cid] !== false}
                onChange={(e) => setVisibleClusters((prev) => ({ ...prev, [cid]: e.target.checked }))}
              />
              <span>{cid === -1 ? "DBSCAN Noise (-1)" : `Cluster ${cid}`}</span>
            </label>
          ))}
        </div>

        <ClusteringSpace3D
          points={cluster3D?.points || []}
          centroids={cluster3D?.centroids || []}
          algorithm={algorithm}
          visibleClusters={visibleClusters}
          selectedSamplePca={userSamplePca}
          onSelectPoint={setHoveredPt}
          cameraPreset={cameraPreset}
          reducedMotion={reducedMotion}
          force2D={force2D}
          fallback2D={<Interactive3DPca points={m3.pca_scatter_points || []} explained={m3.pca_explained_variance_ratio} />}
        />

        {hoveredPt && (
          <div className="mt-3 rounded-xl border border-cyan-500/35 bg-[#071B2E]/70 p-3 text-xs flex flex-wrap items-center justify-between gap-2 font-mono">
            <span>
              Selected Test Sample <strong className="text-[#00E5FF]">#{hoveredPt.sample_id}</strong> • KMeans C{hoveredPt.kmeans_cluster} • DBSCAN{" "}
              {hoveredPt.dbscan_cluster === -1 ? "Noise (-1)" : `C${hoveredPt.dbscan_cluster}`} • PC=({hoveredPt.pc1}, {hoveredPt.pc2}, {hoveredPt.pc3})
            </span>
            <span className="text-slate-300">
              pH={hoveredPt.features?.ph ?? "NaN"} | Sulfate={hoveredPt.features?.Sulfate ?? "NaN"} | Solids={hoveredPt.features?.Solids ?? "NaN"}
            </span>
          </div>
        )}
      </GlassCard>

      {/* Cluster Interpretation & Descriptive Profiles */}
      <GlassCard>
        <div className="flex flex-wrap gap-2 mb-4">
          {clusterIds.map((cid) => (
            <button
              key={cid}
              type="button"
              onClick={() => setSelectedCid(cid)}
              className={`rounded-xl px-4 py-2 text-xs font-bold border transition cursor-pointer ${
                selectedCid === cid
                  ? "bg-[#00E5FF] text-[#030712] border-[#00E5FF]"
                  : "border-slate-500/30 hover:bg-slate-500/10"
              }`}
            >
              Inspect Cluster {cid} ({profiles[cid]?.sample_count_train} train samples)
            </button>
          ))}
        </div>

        {activeProfile && (
          <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-4 text-xs space-y-2 mb-4">
            <div className="text-sm font-bold text-[#00E5FF]">{activeProfile.profile_name}</div>
            <ul className="list-disc pl-5 space-y-1">
              {(activeProfile.key_chemical_traits || []).map((t, i) => (
                <li key={i}>{t}</li>
              ))}
            </ul>
            <div className="opacity-80">
              Contextual Train Potability Rate: <strong>{(activeProfile.contextual_train_potability_rate * 100).toFixed(1)}%</strong> — {activeProfile.labeling_note}
            </div>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 px-2 text-left">Cluster</th>
                <th className="py-2 px-2 text-left">Descriptive Profile</th>
                <th className="py-2 px-2 text-left">Train Count</th>
                {features.map((f) => (
                  <th key={f} className="py-2 px-2 text-left whitespace-nowrap">{f} Med</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {clusterIds.map((cid) => {
                const p = profiles[cid];
                return (
                  <tr key={cid} className="border-b border-slate-500/10">
                    <td className="py-2 px-2 font-bold whitespace-nowrap">Cluster {cid}</td>
                    <td className="py-2 px-2 min-w-[200px]">{p.profile_name}</td>
                    <td className="py-2 px-2 font-mono">{p.sample_count_train}</td>
                    {features.map((f) => (
                      <td key={f} className="py-2 px-2 font-mono">{p.feature_medians?.[f]?.toFixed(2)}</td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Elbow + Centroid Radar */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard>
          <h3 className="font-bold text-base mb-1">K-Means Elbow Inertia &amp; Silhouette Scores (K=2..8)</h3>
          <p className="text-xs opacity-70 mb-3">Compares StandardScaler, MinMaxScaler &amp; RobustScaler</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={elbowData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis dataKey="k" tick={{ fontSize: 10 }} />
                <YAxis yAxisId="left" tick={{ fontSize: 10 }} />
                <YAxis yAxisId="right" orientation="right" domain={[0, 0.14]} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Line yAxisId="left" type="monotone" dataKey="inertia" name="Inertia (Elbow)" stroke="#00E5FF" strokeWidth={2.2} />
                <Line yAxisId="right" type="monotone" dataKey="silhouette_robust" name="Sil (Robust)" stroke="#00E5A0" strokeWidth={2.2} />
                <Line yAxisId="right" type="monotone" dataKey="silhouette_minmax" name="Sil (MinMax)" stroke="#8B5CF6" strokeWidth={2} />
                <Line yAxisId="right" type="monotone" dataKey="silhouette_std" name="Sil (Standard)" stroke="#FFB020" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="font-bold text-base mb-1">Cluster Centroid Radar Comparison</h3>
          <p className="text-xs opacity-70 mb-3">Normalized feature medians per cluster (0-100 dataset scale)</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid strokeOpacity={0.25} />
                <PolarAngleAxis dataKey="feature" tick={{ fontSize: 10 }} />
                <PolarRadiusAxis domain={[0, 100]} tick={false} />
                {clusterIds.map((cid, idx) => (
                  <Radar
                    key={cid}
                    name={`Cluster ${cid}`}
                    dataKey={`Cluster ${cid}`}
                    stroke={colors[idx % colors.length]}
                    fill={colors[idx % colors.length]}
                    fillOpacity={0.24}
                  />
                ))}
                <Legend />
                <Tooltip />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
