import { useEffect, useState } from "react";
import { Binary } from "lucide-react";
import { getConceptLearning } from "../api.js";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";

export default function ConceptLearningPage({ presetsMeta }) {
  const [data, setData] = useState(null);
  const [tab, setTab] = useState("consistent");

  useEffect(() => {
    getConceptLearning().then(setData).catch(() => {});
  }, []);

  const consistent = data?.consistent_subset || {};
  const noisy = data?.noisy_training_subset || {};
  const activeCe = tab === "consistent" ? consistent.candidate_elimination : noisy.candidate_elimination;

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <Binary className="w-5 h-5 text-[#00E5FF]" /> Module 2: Concept Learning (Find-S &amp; Candidate Elimination)
            </h2>
            <p className="text-xs opacity-75">
              Demonstrates Version Space S/G boundaries and inductive bias on discretized training samples from <code>train.csv</code>.
            </p>
          </div>
          <div className="flex gap-2 text-xs">
            <button
              type="button"
              onClick={() => setTab("consistent")}
              className={`rounded-xl px-3 py-1.5 font-bold border cursor-pointer ${
                tab === "consistent" ? "bg-[#00E5FF] text-[#030712] border-[#00E5FF]" : "border-slate-500/30"
              }`}
            >
              Consistent Subset (8 rows)
            </button>
            <button
              type="button"
              onClick={() => setTab("noisy")}
              className={`rounded-xl px-3 py-1.5 font-bold border cursor-pointer ${
                tab === "noisy" ? "bg-[#FFB020] text-[#030712] border-[#FFB020]" : "border-slate-500/30"
              }`}
            >
              Noisy Real Slice (Collapse Demo)
            </button>
          </div>
        </div>

        {data?.discretization_rules && (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-[11px] mb-4">
            {Object.entries(data.discretization_rules).map(([attr, rule]) => (
              <div key={attr} className="rounded-xl border border-slate-500/20 p-2.5 bg-slate-900/25">
                <strong className="text-[#00E5FF] block">{attr}</strong>
                <span className="opacity-75">{rule}</span>
              </div>
            ))}
          </div>
        )}

        {tab === "noisy" && noisy.honest_explanation && (
          <div className="mb-4 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200">
            <strong>Version Space Collapse (Step {activeCe?.collapsed_at_step}):</strong> {noisy.honest_explanation}
          </div>
        )}

        {activeCe?.trace && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-500/20 opacity-75">
                  <th className="py-2 px-2.5 text-left">Step</th>
                  <th className="py-2 px-2.5 text-left">Label</th>
                  <th className="py-2 px-2.5 text-left">Instance</th>
                  <th className="py-2 px-2.5 text-left">S Count / Sample</th>
                  <th className="py-2 px-2.5 text-left">G Count / Sample</th>
                  <th className="py-2 px-2.5 text-left">Action</th>
                </tr>
              </thead>
              <tbody>
                {activeCe.trace.map((row) => (
                  <tr key={row.step} className="border-b border-slate-500/10">
                    <td className="py-2 px-2.5 font-mono">{row.step}</td>
                    <td className="py-2 px-2.5 font-mono font-bold">
                      <span className={row.label === 1 ? "text-[#00E5A0]" : "text-[#FF4757]"}>{row.label}</span>
                    </td>
                    <td className="py-2 px-2.5 font-mono text-[10.5px]">
                      {Object.entries(row.instance).map(([k, v]) => `${k}=${v}`).join(", ")}
                    </td>
                    <td className="py-2 px-2.5 font-mono text-[10.5px]">
                      [{row.S_count}] {row.S_boundary?.[0] ? Object.values(row.S_boundary[0]).join(", ") : "∅"}
                    </td>
                    <td className="py-2 px-2.5 font-mono text-[10.5px]">
                      [{row.G_count}] {row.G_boundary?.[0] ? Object.values(row.G_boundary[0]).join(", ") : "∅"}
                    </td>
                    <td className="py-2 px-2.5 opacity-80">{row.action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </GlassCard>

      {tab === "consistent" && consistent.find_s?.final_hypothesis && (
        <GlassCard>
          <h3 className="font-bold text-base mb-2">Find-S Final Specific Hypothesis</h3>
          <div className="flex flex-wrap gap-2 text-xs font-mono">
            {Object.entries(consistent.find_s.final_hypothesis).map(([k, v]) => (
              <span key={k} className="rounded-xl border border-cyan-500/35 bg-cyan-500/10 px-3 py-1.5">
                {k}: <strong className="text-[#00E5FF]">{v}</strong>
              </span>
            ))}
          </div>
        </GlassCard>
      )}
    </div>
  );
}
