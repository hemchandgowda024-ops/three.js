import { useEffect, useState } from "react";
import { Printer, Trash2 } from "lucide-react";
import { deleteHistory, getReport } from "../api.js";
import { GlassCard, MandatoryDisclaimer, PriorityBadge } from "../components/UiPrimitives.jsx";

export default function HistoryReportsPage({ history, selectedReportUid, onRefreshHistory, onSelectReportUid }) {
  const [report, setReport] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    const uid = selectedReportUid || history?.[0]?.sample_uid;
    if (!uid) {
      setReport(null);
      return;
    }
    getReport(uid)
      .then((data) => {
        setReport(data);
        setErr(null);
      })
      .catch((e) => setErr(e.message));
  }, [selectedReportUid, history]);

  async function handleDelete(uid) {
    await deleteHistory(uid);
    if (selectedReportUid === uid) onSelectReportUid(null);
    onRefreshHistory();
  }

  return (
    <div className="space-y-6">
      <div className="no-print space-y-6">
        <GlassCard>
          <h2 className="text-xl font-bold mb-1">Sample Analysis History (Local SQLite)</h2>
          <p className="text-xs opacity-75 mb-4">
            Timestamps denote when samples were analyzed locally in SQLite—not real-time sensor capture timestamps.
          </p>

          {history?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-500/20 opacity-75">
                    <th className="py-2 text-left">Sample UID</th>
                    <th className="py-2 text-left">Analyzed UTC</th>
                    <th className="py-2 text-left">Priority</th>
                    <th className="py-2 text-left">P(Potable)</th>
                    <th className="py-2 text-left">Pred pH</th>
                    <th className="py-2 text-left">Anom Score</th>
                    <th className="py-2 text-left">Cluster</th>
                    <th className="py-2 text-left">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((h) => (
                    <tr
                      key={h.sample_uid}
                      className={`border-b border-slate-500/10 ${report?.sample_uid === h.sample_uid ? "bg-cyan-500/10" : ""}`}
                    >
                      <td className="py-2 font-mono font-bold text-[#00D9FF]">{h.sample_uid}</td>
                      <td className="py-2 font-mono">{h.created_at_utc}</td>
                      <td className="py-2"><PriorityBadge level={h.priority_level} /></td>
                      <td className="py-2 font-mono">
                        {h.potable_probability !== null ? `${(h.potable_probability * 100).toFixed(1)}%` : "-"}
                      </td>
                      <td className="py-2 font-mono">{h.predicted_ph?.toFixed(3) ?? "-"}</td>
                      <td className="py-2 font-mono">{h.anomaly_score?.toFixed(4) ?? "-"}</td>
                      <td className="py-2">C{h.cluster_id ?? "-"}</td>
                      <td className="py-2 flex gap-3">
                        <button
                          type="button"
                          onClick={() => onSelectReportUid(h.sample_uid)}
                          className="text-[#00D9FF] font-semibold hover:underline cursor-pointer"
                        >
                          View Report
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(h.sample_uid)}
                          aria-label={`Delete ${h.sample_uid}`}
                          className="text-red-400 hover:text-red-300 cursor-pointer"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-500/30 p-6 text-center text-xs opacity-75">
              No saved samples in SQLite yet. Analyze a water sample on <strong>Water Sample Analyzer</strong> to generate a report.
            </div>
          )}
        </GlassCard>
      </div>

      {err && <div className="text-red-400 text-xs">{err}</div>}

      {/* Printable Screening Report (Section 18) */}
      {report && (
        <div className="print-only-block glass-card rounded-2xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-500/20 pb-4">
            <div>
              <h3 className="text-xl font-bold">{report.report_title}</h3>
              <div className="text-xs opacity-75 font-mono">
                Sample ID: {report.sample_uid} | Analyzed UTC: {report.analyzed_at_utc} | Model Version: {report.model_version}
              </div>
            </div>
            <button
              type="button"
              onClick={() => window.print()}
              className="no-print rounded-xl bg-[#00D9FF] text-[#071521] px-4 py-2 text-xs font-bold flex items-center gap-1.5 hover:brightness-110 cursor-pointer"
            >
              <Printer className="w-4 h-4" /> Print / Export PDF
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <strong className="text-sm">Laboratory Review Priority:</strong>
            <PriorityBadge level={report.laboratory_priority?.level} />
          </div>
          <p className="text-xs opacity-85">{report.laboratory_priority?.summary}</p>

          <div>
            <h4 className="text-xs font-bold uppercase tracking-wider opacity-75 mb-2">Input Measurements</h4>
            <div className="grid grid-cols-3 sm:grid-cols-5 gap-2 text-xs font-mono">
              {Object.entries(report.inputs || {}).map(([k, v]) => (
                <div key={k} className="rounded-lg border border-slate-500/20 p-2">
                  <span className="opacity-65 block font-sans">{k}</span>
                  <strong>{v === null ? "Missing (NaN)" : Number(v).toFixed(3)}</strong>
                </div>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div className="rounded-xl border border-slate-500/20 p-3 space-y-1">
              <div className="font-bold">Model Outputs</div>
              <div>Regression pH Estimate: <code>{report.regression?.predicted_value?.toFixed(3) ?? "N/A"}</code></div>
              <div>Classification: <code>{report.classification?.label_text}</code> (P={(report.classification?.potable_probability * 100).toFixed(2)}%)</div>
              <div>Isolation Forest: <code>{report.anomaly?.flag_text}</code> (score {report.anomaly?.decision_score?.toFixed(4)})</div>
              <div>Water Profile Cluster: <code>{report.clustering?.profile_name}</code></div>
            </div>
            <div className="rounded-xl border border-slate-500/20 p-3 space-y-1">
              <div className="font-bold">Explainable AI Summary (Top Local Contributions)</div>
              {(report.explainable_ai?.local_contributions || []).slice(0, 4).map((c) => (
                <div key={c.feature}>
                  {c.feature}: shift {c.local_prob_contribution >= 0 ? "+" : ""}{c.local_prob_contribution} (Z={c.z_score}σ)
                </div>
              ))}
            </div>
          </div>

          <MandatoryDisclaimer text={report.limitations_and_disclaimer} />
        </div>
      )}
    </div>
  );
}
