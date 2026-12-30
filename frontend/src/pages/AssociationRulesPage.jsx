import { useEffect, useState } from "react";
import { Network } from "lucide-react";
import { getAprioriNetwork } from "../api.js";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";
import { AssociationGraph3D } from "../visualizations/MlLabScenes3D.tsx";

export default function AssociationRulesPage({
  evaluations,
  presetsMeta,
  reducedMotion = false,
  force2D = false,
}) {
  const m3Ap = evaluations?.member3?.apriori_association_mining || {};
  const [minSupport, setMinSupport] = useState(0.03);
  const [minConfidence, setMinConfidence] = useState(0.5);
  const [minLift, setMinLift] = useState(1.01);
  const [network, setNetwork] = useState(null);
  const [selectedRuleIdx, setSelectedRuleIdx] = useState(0);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => {
      setLoading(true);
      getAprioriNetwork(minSupport, minConfidence, minLift)
        .then((data) => {
          setNetwork(data);
          setSelectedRuleIdx(0);
        })
        .catch(() => {})
        .finally(() => setLoading(false));
    }, 180);
    return () => clearTimeout(timer);
  }, [minSupport, minConfidence, minLift]);

  const rules = network?.rules || m3Ap.top_rules || [];
  const selectedRule = rules[selectedRuleIdx] || rules[0] || null;

  const fallback2D = (
    <div className="p-4 space-y-2 max-h-[400px] overflow-y-auto text-xs">
      {rules.slice(0, 15).map((r, idx) => (
        <div
          key={idx}
          onClick={() => setSelectedRuleIdx(idx)}
          className={`rounded-xl border p-2.5 flex justify-between cursor-pointer ${
            selectedRuleIdx === idx ? "border-[#00E5FF] bg-cyan-500/15" : "border-slate-600/30"
          }`}
        >
          <span><code>{r.antecedent}</code> ➔ <code>{r.consequent}</code></span>
          <span className="font-mono text-[#00E5FF]">Sup {r.support} • Conf {(r.confidence * 100).toFixed(1)}% • Lift {r.lift}</span>
        </div>
      ))}
    </div>
  );

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
        <strong>Statistical Co-occurrence Only:</strong> Association does not imply causation. Apriori rules reflect quartile co-occurrence across the historical training set.
      </div>

      {/* Filters + 3D Knowledge Graph */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <Network className="w-5 h-5 text-[#00E5FF]" /> 3D Association Rule Knowledge Graph
            </h2>
            <p className="text-xs opacity-75">
              Engine: <code>{network?.engine || m3Ap.engine || "mlxtend.apriori"}</code> • Frequent:{" "}
              <strong>{network?.frequent_itemsets_count ?? m3Ap.frequent_itemsets_count}</strong> • Closed:{" "}
              <strong>{network?.closed_itemsets_count ?? m3Ap.closed_itemsets_count}</strong> • Matching Rules:{" "}
              <strong>{rules.length}</strong> {loading ? "(mining...)" : ""}
            </p>
          </div>
        </div>

        {/* Sliders: Min Support, Min Confidence, Min Lift */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-5">
          <div className="rounded-xl border border-slate-500/20 p-3 bg-slate-900/25 text-xs">
            <div className="flex justify-between font-semibold mb-1">
              <span>Min Support</span>
              <span className="font-mono text-[#00E5FF]">{minSupport.toFixed(3)}</span>
            </div>
            <input
              type="range"
              min="0.015"
              max="0.15"
              step="0.005"
              value={minSupport}
              onChange={(e) => setMinSupport(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="rounded-xl border border-slate-500/20 p-3 bg-slate-900/25 text-xs">
            <div className="flex justify-between font-semibold mb-1">
              <span>Min Confidence</span>
              <span className="font-mono text-[#00E5A0]">{(minConfidence * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min="0.30"
              max="0.80"
              step="0.02"
              value={minConfidence}
              onChange={(e) => setMinConfidence(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="rounded-xl border border-slate-500/20 p-3 bg-slate-900/25 text-xs">
            <div className="flex justify-between font-semibold mb-1">
              <span>Min Lift</span>
              <span className="font-mono text-[#FFB020]">{minLift.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.95"
              max="1.50"
              step="0.02"
              value={minLift}
              onChange={(e) => setMinLift(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-8">
            {rules.length ? (
              <AssociationGraph3D
                rules={rules}
                itemSupports={network?.item_supports || {}}
                selectedRuleIdx={selectedRuleIdx}
                onSelectRule={setSelectedRuleIdx}
                reducedMotion={reducedMotion}
                force2D={force2D}
                fallback2D={fallback2D}
              />
            ) : (
              <div className="h-[430px] rounded-2xl border border-dashed border-slate-600/40 flex items-center justify-center text-xs opacity-75">
                No Apriori rules match Support ≥ {minSupport}, Confidence ≥ {(minConfidence * 100).toFixed(0)}%, Lift ≥ {minLift}. Lower filters to explore rules.
              </div>
            )}
          </div>

          {/* Selected Connection Inspector */}
          <div className="lg:col-span-4 space-y-3">
            {selectedRule ? (
              <div className="rounded-2xl border border-cyan-500/35 bg-[#071B2E]/75 p-4 space-y-3 text-xs">
                <div className="text-[10px] font-bold uppercase tracking-wider text-[#00E5FF]">
                  Selected Association Rule #{selectedRuleIdx + 1}
                </div>
                <div className="space-y-1.5">
                  <div className="rounded-lg border border-slate-600/30 p-2.5">
                    <span className="opacity-65 block text-[10px]">Antecedent (IF)</span>
                    <strong className="font-mono text-[#38BDF8]">{selectedRule.antecedent}</strong>
                  </div>
                  <div className="rounded-lg border border-slate-600/30 p-2.5">
                    <span className="opacity-65 block text-[10px]">Consequent (THEN)</span>
                    <strong className="font-mono text-[#00E5A0]">{selectedRule.consequent}</strong>
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono text-center">
                  <div className="rounded-lg border border-slate-600/30 p-2">
                    <span className="font-sans opacity-65 block text-[10px]">Support</span>
                    <strong className="text-[#00E5FF]">{selectedRule.support}</strong>
                  </div>
                  <div className="rounded-lg border border-slate-600/30 p-2">
                    <span className="font-sans opacity-65 block text-[10px]">Confidence</span>
                    <strong className="text-[#00E5A0]">{(selectedRule.confidence * 100).toFixed(1)}%</strong>
                  </div>
                  <div className="rounded-lg border border-slate-600/30 p-2">
                    <span className="font-sans opacity-65 block text-[10px]">Lift</span>
                    <strong className="text-[#FFB020]">{selectedRule.lift}</strong>
                  </div>
                </div>
                {selectedRule.conviction !== null && selectedRule.conviction !== undefined && (
                  <div className="font-mono text-[11px] opacity-75">
                    Conviction: {selectedRule.conviction}
                  </div>
                )}
                <p className="text-[11px] opacity-75 m-0">
                  Association does not imply causation; rules show co-occurring quartile buckets in training data.
                </p>
              </div>
            ) : (
              <div className="rounded-2xl border border-slate-500/20 p-6 text-center text-xs opacity-70">
                Click any rule edge or row to inspect metrics.
              </div>
            )}
          </div>
        </div>
      </GlassCard>

      {/* Rules Table */}
      <GlassCard>
        <h3 className="font-bold text-base mb-3">Filtered Apriori Rules ({rules.length})</h3>
        <div className="overflow-x-auto max-h-80">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 text-left">Antecedent</th>
                <th className="py-2 text-left">Consequent</th>
                <th className="py-2 text-left">Support</th>
                <th className="py-2 text-left">Confidence</th>
                <th className="py-2 text-left">Lift</th>
              </tr>
            </thead>
            <tbody>
              {rules.map((r, idx) => (
                <tr
                  key={idx}
                  onClick={() => setSelectedRuleIdx(idx)}
                  className={`border-b border-slate-500/10 cursor-pointer hover:bg-cyan-500/10 ${
                    selectedRuleIdx === idx ? "bg-cyan-500/15" : ""
                  }`}
                >
                  <td className="py-2 font-mono">{r.antecedent}</td>
                  <td className="py-2 font-mono text-[#00E5A0]">{r.consequent}</td>
                  <td className="py-2 font-mono">{r.support}</td>
                  <td className="py-2 font-mono">{(r.confidence * 100).toFixed(1)}%</td>
                  <td className="py-2 font-mono text-[#FFB020]">{r.lift}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </GlassCard>
    </div>
  );
}
