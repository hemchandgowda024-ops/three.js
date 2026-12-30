import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { getDatasetRecords } from "../api.js";
import { CorrelationHeatmap, GlassCard } from "../components/UiPrimitives.jsx";

export default function DatasetIntelligencePage({ summary }) {
  const features = (summary?.descriptive_stats || []).map((r) => r.feature);
  const [histFeat, setHistFeat] = useState(features[0] || "ph");

  // Interactive Dataset Preview state
  const [potFilter, setPotFilter] = useState("all");
  const [missingOnly, setMissingOnly] = useState(false);
  const [sortBy, setSortBy] = useState("sample_id");
  const [sortDir, setSortDir] = useState("asc");
  const [offset, setOffset] = useState(0);
  const limit = 15;
  const [tableData, setTableData] = useState({ total: 0, rows: [] });

  useEffect(() => {
    getDatasetRecords({ potability: potFilter, missing_only: missingOnly, sort_by: sortBy, sort_dir: sortDir, limit, offset })
      .then(setTableData)
      .catch(() => {});
  }, [potFilter, missingOnly, sortBy, sortDir, offset]);

  return (
    <div className="space-y-6">
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold">Dataset Intelligence &amp; Exploratory Audit</h2>
            <p className="text-xs opacity-75">
              Shape: {summary?.shape?.rows} rows x {summary?.shape?.columns} columns | Duplicates: {summary?.duplicate_rows} | Missing cells:{" "}
              {summary?.missing_cells_pct}% ({summary?.incomplete_rows_count} rows affected). Never modifies raw CSV.
            </p>
          </div>
          <a
            href="/api/dataset/download-cleaned"
            download="jalrakshak_cleaned_reference.csv"
            className="rounded-xl bg-[#00D9FF] text-[#071521] px-4 py-2 text-xs font-bold flex items-center gap-1.5 hover:brightness-110"
          >
            <Download className="w-4 h-4" /> Download Cleaned Reference CSV
          </a>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4 text-xs">
          <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-3">
            <strong>Before Preprocessing:</strong> {summary?.preprocessing_summary?.before}
          </div>
          <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3">
            <strong>After Preprocessing:</strong> {summary?.preprocessing_summary?.after}
          </div>
        </div>
      </GlassCard>

      {/* Descriptive Stats + Box-Plot Quartiles by Class */}
      <GlassCard>
        <h3 className="font-bold text-base mb-3">Feature Descriptions &amp; Descriptive Statistics</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 text-left">Feature</th>
                <th className="py-2 text-left">Count</th>
                <th className="py-2 text-left">Min</th>
                <th className="py-2 text-left">Q25</th>
                <th className="py-2 text-left">Median</th>
                <th className="py-2 text-left">Mean</th>
                <th className="py-2 text-left">Q75</th>
                <th className="py-2 text-left">Max</th>
                <th className="py-2 text-left">Std Dev</th>
              </tr>
            </thead>
            <tbody>
              {(summary?.descriptive_stats || []).map((r) => (
                <tr key={r.feature} className="border-b border-slate-500/10">
                  <td className="py-2 font-semibold">{r.feature}</td>
                  <td className="py-2 font-mono">{r.count}</td>
                  <td className="py-2 font-mono">{r.min}</td>
                  <td className="py-2 font-mono">{r.q25}</td>
                  <td className="py-2 font-mono text-[#00D9FF]">{r.median}</td>
                  <td className="py-2 font-mono">{r.mean}</td>
                  <td className="py-2 font-mono">{r.q75}</td>
                  <td className="py-2 font-mono">{r.max}</td>
                  <td className="py-2 font-mono">{r.std}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Interactive Histogram + Class Box-Plot Quartiles */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard>
          <div className="flex items-center justify-between gap-2 mb-3">
            <h3 className="font-bold text-base">Interactive Feature Histogram</h3>
            <select
              value={histFeat}
              onChange={(e) => setHistFeat(e.target.value)}
              className="themed-input rounded-lg px-2.5 py-1 text-xs"
            >
              {features.map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary?.histograms?.[histFeat] || []}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="non_potable" name="Non-Potable (0)" fill="#FF4757" isAnimationActive={false} />
                <Bar dataKey="potable" name="Potable (1)" fill="#00E5A0" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="font-bold text-base mb-1">Potability-Based Box-Plot Quartiles</h3>
          <p className="text-xs opacity-70 mb-3">Compares [Min | Q25 – Median – Q75 | Max] across Class 0 vs Class 1</p>
          <div className="overflow-x-auto max-h-64">
            <table className="w-full text-[11px]">
              <thead>
                <tr className="border-b border-slate-500/20 opacity-75">
                  <th className="py-1.5 text-left">Feature</th>
                  <th className="py-1.5 text-left">Non-Potable (0) IQR [Q25..Med..Q75]</th>
                  <th className="py-1.5 text-left">Potable (1) IQR [Q25..Med..Q75]</th>
                </tr>
              </thead>
              <tbody>
                {(summary?.boxplots || []).map((b) => (
                  <tr key={b.feature} className="border-b border-slate-500/10">
                    <td className="py-1.5 font-semibold">{b.feature}</td>
                    <td className="py-1.5 font-mono text-red-300">
                      [{b.non_potable.q25} — {b.non_potable.median} — {b.non_potable.q75}]
                    </td>
                    <td className="py-1.5 font-mono text-emerald-300">
                      [{b.potable.q25} — {b.potable.median} — {b.potable.q75}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </GlassCard>
      </div>

      {/* Correlation Heatmap */}
      <GlassCard>
        <h3 className="font-bold text-base mb-2">Correlation Heatmap (All Features + Target)</h3>
        <CorrelationHeatmap matrix={summary?.correlation_matrix} />
      </GlassCard>

      {/* Filterable Dataset Preview */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="font-bold text-base">Filterable &amp; Sortable Dataset Explorer</h3>
            <p className="text-xs opacity-70">Showing {tableData.rows.length} of {tableData.total} matching records</p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              value={potFilter}
              onChange={(e) => { setPotFilter(e.target.value); setOffset(0); }}
              className="themed-input rounded-lg px-2.5 py-1.5"
            >
              <option value="all">All Potability Labels</option>
              <option value="1">Potable Only (1)</option>
              <option value="0">Non-Potable Only (0)</option>
            </select>
            <label className="flex items-center gap-1.5 px-2 cursor-pointer">
              <input
                type="checkbox"
                checked={missingOnly}
                onChange={(e) => { setMissingOnly(e.target.checked); setOffset(0); }}
              />
              Incomplete Rows Only
            </label>
            <select value={sortBy} onChange={(e) => setSortBy(e.target.value)} className="themed-input rounded-lg px-2.5 py-1.5">
              <option value="sample_id">Sort: sample_id</option>
              {features.map((f) => (
                <option key={f} value={f}>Sort: {f}</option>
              ))}
            </select>
            <select value={sortDir} onChange={(e) => setSortDir(e.target.value)} className="themed-input rounded-lg px-2 py-1.5">
              <option value="asc">Asc</option>
              <option value="desc">Desc</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-[11px] font-mono">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 text-left">id</th>
                {features.map((f) => (
                  <th key={f} className="py-2 text-left">{f.slice(0, 7)}</th>
                ))}
                <th className="py-2 text-left">Pot</th>
              </tr>
            </thead>
            <tbody>
              {tableData.rows.map((r) => (
                <tr key={r.sample_id} className="border-b border-slate-500/10">
                  <td className="py-1.5 font-bold">{r.sample_id}</td>
                  {features.map((f) => (
                    <td key={f} className="py-1.5">
                      {r[f] === null || r[f] === undefined ? <span className="text-amber-400">NaN</span> : Number(r[f]).toFixed(2)}
                    </td>
                  ))}
                  <td className="py-1.5 font-bold">{r.Potability}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-3 flex items-center justify-end gap-2 text-xs">
          <button
            type="button"
            disabled={offset === 0}
            onClick={() => setOffset((o) => Math.max(0, o - limit))}
            className="rounded-lg border border-slate-500/30 px-3 py-1 disabled:opacity-40 cursor-pointer"
          >
            Prev
          </button>
          <span className="opacity-75">Offset {offset}</span>
          <button
            type="button"
            disabled={offset + limit >= tableData.total}
            onClick={() => setOffset((o) => o + limit)}
            className="rounded-lg border border-slate-500/30 px-3 py-1 disabled:opacity-40 cursor-pointer"
          >
            Next
          </button>
        </div>
      </GlassCard>
    </div>
  );
}
