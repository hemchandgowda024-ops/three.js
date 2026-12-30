import { useEffect, useState } from "react";
import { Award } from "lucide-react";
import { getSyllabusCoverage } from "../api.js";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";

export default function SyllabusCoveragePage({ presetsMeta, onNavigatePage }) {
  const [items, setItems] = useState([]);

  useEffect(() => {
    getSyllabusCoverage()
      .then((res) => setItems(res.items || []))
      .catch(() => {});
  }, []);

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <GlassCard>
        <div className="mb-4">
          <h2 className="text-xl font-bold flex items-center gap-2">
            <Award className="w-5 h-5 text-[#00E5FF]" /> Academic Syllabus Coverage (BCIML503 Modules 1–5)
          </h2>
          <p className="text-xs opacity-75">
            Live mapping from VVCE Semester V Machine Learning syllabus topics to implemented code, verified outputs, and interactive 3D views.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 text-left">Module</th>
                <th className="py-2 text-left">Topic</th>
                <th className="py-2 text-left">Algorithm / Method</th>
                <th className="py-2 text-left">Status</th>
                <th className="py-2 text-left">Measured Output</th>
                <th className="py-2 text-left">Interactive View</th>
              </tr>
            </thead>
            <tbody>
              {items.map((it, idx) => (
                <tr key={idx} className="border-b border-slate-500/10 align-top">
                  <td className="py-2.5 font-semibold text-[#38BDF8]">{it.module}</td>
                  <td className="py-2.5 font-semibold">{it.topic}</td>
                  <td className="py-2.5 opacity-85">{it.algorithm}</td>
                  <td className="py-2.5">
                    <span className="rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[10.5px] font-semibold text-[#00E5A0] whitespace-nowrap">
                      {it.status}
                    </span>
                  </td>
                  <td className="py-2.5 font-mono text-[11px]">{it.actual_output}</td>
                  <td className="py-2.5">
                    {onNavigatePage && (
                      <button
                        type="button"
                        onClick={() => onNavigatePage(it.page_id)}
                        className="text-[#00E5FF] font-semibold hover:underline whitespace-nowrap cursor-pointer"
                      >
                        {it.page_label} →
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </GlassCard>
    </div>
  );
}
