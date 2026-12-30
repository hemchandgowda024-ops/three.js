import { useState } from "react";
import { Download, FileSpreadsheet, Upload } from "lucide-react";
import { runBatchCsvText, runHoldoutBatch } from "../api.js";
import { GlassCard, MandatoryDisclaimer, PriorityBadge } from "../components/UiPrimitives.jsx";

export default function BatchAnalysisPage({ presetsMeta }) {
  const [batchResult, setBatchResult] = useState(null);
  const [batchErr, setBatchErr] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);

  async function handleHoldout() {
    setBatchLoading(true);
    setBatchErr(null);
    try {
      const data = await runHoldoutBatch(25);
      setBatchResult(data);
    } catch (err) {
      setBatchErr(err.message);
    } finally {
      setBatchLoading(false);
    }
  }

  async function handleUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBatchLoading(true);
    setBatchErr(null);
    try {
      const txt = await file.text();
      const data = await runBatchCsvText(txt);
      setBatchResult(data);
    } catch (err) {
      setBatchErr(err.message);
    } finally {
      setBatchLoading(false);
    }
  }

  function downloadBatchCsv() {
    const rows = batchResult?.results || [];
    if (!rows.length) return;
    const cols = Object.keys(rows[0]);
    const csv = [
      cols.join(","),
      ...rows.map((r) =>
        cols.map((c) => `"${String(r[c] ?? "").replaceAll('"', '""')}"`).join(",")
      ),
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "jalrakshak_batch_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <FileSpreadsheet className="w-5 h-5 text-[#00E5FF]" /> Batch CSV Screening &amp; Input Drift Monitor
            </h2>
            <p className="text-xs opacity-75">
              Upload any CSV containing the 9 physicochemical columns or run screening on the unseen holdout slice.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="rounded-xl border border-slate-500/30 px-3.5 py-2 text-xs font-semibold hover:bg-slate-500/10 flex items-center gap-1.5 cursor-pointer">
              <Upload className="w-4 h-4" />
              <span>Upload CSV File</span>
              <input type="file" accept=".csv,text/csv" onChange={handleUpload} className="hidden" />
            </label>
            <button
              type="button"
              onClick={handleHoldout}
              disabled={batchLoading}
              className="rounded-xl bg-[#00E5FF] text-[#030712] px-4 py-2 text-xs font-bold hover:brightness-110 cursor-pointer"
            >
              {batchLoading ? "Screening..." : "Screen Top 25 Unseen Holdout Rows"}
            </button>
          </div>
        </div>

        {batchErr && <div className="rounded-xl border border-red-500/40 bg-red-500/15 p-3 text-xs text-red-300 mb-4">{batchErr}</div>}

        {!batchResult && !batchLoading && (
          <div className="rounded-2xl border border-dashed border-slate-500/30 p-10 text-center text-xs opacity-75">
            Upload a CSV file or click <strong>Screen Top 25 Unseen Holdout Rows</strong> to execute batch M1–M3 screening and Z-shift drift checks.
          </div>
        )}

        {batchResult && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
              <div className="rounded-xl border border-slate-500/20 p-3">
                <span className="opacity-70 block">Total Processed</span>
                <strong className="font-mono text-lg">{batchResult.summary.total_processed}</strong>
              </div>
              <div className="rounded-xl border border-slate-500/20 p-3">
                <span className="opacity-70 block">Pred Potable / Non</span>
                <strong className="font-mono text-lg">
                  {batchResult.summary.predicted_potable_count} / {batchResult.summary.predicted_non_potable_count}
                </strong>
              </div>
              <div className="rounded-xl border border-slate-500/20 p-3">
                <span className="opacity-70 block">Anomalies Flagged</span>
                <strong className="font-mono text-lg text-[#8B5CF6]">{batchResult.summary.anomaly_count}</strong>
              </div>
              <div className="rounded-xl border border-slate-500/20 p-3">
                <span className="opacity-70 block">Invalid Rows</span>
                <strong className="font-mono text-lg text-[#FF4757]">{batchResult.summary.invalid_rows}</strong>
              </div>
              <div className="rounded-xl border border-slate-500/20 p-3">
                <span className="opacity-70 block">Drift Monitor</span>
                <strong className="text-lg text-[#00E5A0]">{batchResult.drift_report.overall_status}</strong>
                <span className="text-[10px] opacity-70 block font-mono">Max |Z| = {batchResult.drift_report.max_abs_z_shift}</span>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span>
                Cluster Split:{" "}
                {Object.entries(batchResult.summary.cluster_distribution || {})
                  .map(([k, v]) => `${k}: ${v}`)
                  .join(" | ")}
              </span>
              <button
                type="button"
                onClick={downloadBatchCsv}
                className="rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 font-bold text-[#00E5FF] flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> Download Batch Results CSV
              </button>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-500/20 opacity-75">
                    <th className="py-1.5 text-left">Feature</th>
                    <th className="py-1.5 text-left">Batch Mean</th>
                    <th className="py-1.5 text-left">Train Mean</th>
                    <th className="py-1.5 text-left">Mean Z-Shift</th>
                    <th className="py-1.5 text-left">Out-of-Range %</th>
                    <th className="py-1.5 text-left">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResult.drift_report.features.map((f) => (
                    <tr key={f.feature} className="border-b border-slate-500/10">
                      <td className="py-1.5 font-semibold">{f.feature}</td>
                      <td className="py-1.5 font-mono">{f.batch_mean ?? "-"}</td>
                      <td className="py-1.5 font-mono">{f.train_mean ?? "-"}</td>
                      <td className="py-1.5 font-mono">{f.mean_z_shift ?? "-"}</td>
                      <td className="py-1.5 font-mono">{f.out_of_train_range_pct}%</td>
                      <td className="py-1.5">{f.drift_status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="overflow-x-auto max-h-72">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-500/20 opacity-75">
                    <th className="py-1.5 text-left">Row</th>
                    <th className="py-1.5 text-left">Priority</th>
                    <th className="py-1.5 text-left">Class</th>
                    <th className="py-1.5 text-left">Prob</th>
                    <th className="py-1.5 text-left">Anomaly Score</th>
                    <th className="py-1.5 text-left">Cluster</th>
                    <th className="py-1.5 text-left">Est. pH</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResult.results.map((r) => (
                    <tr key={r.row_index} className="border-b border-slate-500/10">
                      <td className="py-1.5 font-mono">{r.row_index}</td>
                      <td className="py-1.5"><PriorityBadge level={r.priority_level} /></td>
                      <td className="py-1.5">{r.predicted_class || r.errors}</td>
                      <td className="py-1.5 font-mono">{r.potable_probability ?? "-"}</td>
                      <td className="py-1.5 font-mono">{r.anomaly_score ?? "-"}</td>
                      <td className="py-1.5">{r.cluster_id !== null ? `C${r.cluster_id}` : "-"}</td>
                      <td className="py-1.5 font-mono">{r.estimated_ph ?? "-"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </GlassCard>
    </div>
  );
}
