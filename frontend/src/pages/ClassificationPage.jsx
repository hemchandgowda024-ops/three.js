import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, ShieldCheck } from "lucide-react";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";
import { ClassificationArena3D } from "../visualizations/MlLabScenes3D.tsx";

const METRIC_OPTIONS = [
  { key: "test_roc_auc", label: "ROC-AUC" },
  { key: "test_accuracy_at_05", label: "Accuracy" },
  { key: "test_precision_potable_at_05", label: "Precision (Potable=1)" },
  { key: "test_recall_potable_at_05", label: "Recall (Potable=1)" },
  { key: "test_f1_macro_at_05", label: "Macro F1-Score" },
];

export default function ClassificationPage({
  evaluations,
  presetsMeta,
  reducedMotion = false,
  force2D = false,
}) {
  const m2 = evaluations?.member2 || {};
  const tm2 = m2.test_metrics_at_tuned_threshold || {};
  const cm = tm2.confusion_matrix || [[0, 0], [0, 0]];
  const comp = m2.classifier_comparison || [];
  const [metricKey, setMetricKey] = useState("test_roc_auc");
  const [inspectedModel, setInspectedModel] = useState(m2.selected_classifier || "BaggingClassifier");
  const [selectedCmCell, setSelectedCmCell] = useState("fp");

  const rocModels = Object.entries(m2.roc_curves_data || {});
  const rocPalette = ["#00E5FF", "#00E5A0", "#FFB020", "#FF4757", "#8B5CF6", "#EC4899", "#38BDF8", "#94A3B8"];

  const rocSeries = rocModels.map(([name, info], i) => ({
    name: `${name} (${info.auc})`,
    points: info.points,
    color: rocPalette[i % rocPalette.length],
  }));

  const inspectedRow = comp.find((r) => r.model === inspectedModel) || comp[0] || {};
  const falsePotableCount = cm[0]?.[1] ?? 0;
  const nonPotableRecall = tm2.recall_not_potable_0 ?? 0;

  const cmDescriptions = {
    tn: `True Negative (${cm[0][0]}): Correctly flagged Non-Potable (0) samples.`,
    fp: `False-Potable (${cm[0][1]}): Non-Potable samples predicted as Potable (1) — highest public-health screening risk.`,
    fn: `False Negative (${cm[1][0]}): Potable samples conservatively flagged as Non-Potable (0) for lab review.`,
    tp: `True Positive (${cm[1][1]}): Correctly identified Potable (1) pattern samples.`,
  };

  const barFallback2D = (
    <div className="h-[340px] p-2">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={comp}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
          <XAxis dataKey="model" tick={{ fontSize: 9 }} angle={-18} textAnchor="end" height={58} />
          <YAxis domain={[0, 0.85]} tick={{ fontSize: 10 }} />
          <Tooltip />
          <Bar dataKey={metricKey} name={metricKey} fill="#00E5FF" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      {/* 3D Classification Arena */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-xl font-bold flex items-center gap-2">
              <ShieldCheck className="w-5 h-5 text-[#00E5FF]" /> 3D Classification Arena
            </h2>
            <p className="text-xs opacity-75">
              Positive class: <strong>Potable (1)</strong> • Validation selection by 5-fold CV ROC-AUC (no test peeking or artificial score inflation).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {METRIC_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => setMetricKey(opt.key)}
                className={`rounded-xl px-3 py-1.5 text-xs font-semibold border transition cursor-pointer ${
                  metricKey === opt.key
                    ? "bg-[#00E5FF] text-[#030712] border-[#00E5FF] font-bold"
                    : "border-slate-500/30 hover:bg-slate-500/10"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <ClassificationArena3D
          models={comp}
          metricKey={metricKey}
          selectedModel={m2.selected_classifier}
          onSelectModel={setInspectedModel}
          reducedMotion={reducedMotion}
          force2D={force2D}
          fallback2D={barFallback2D}
        />

        {/* Selected & Inspected Model Indicators */}
        <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="rounded-xl border border-[#00E5A0]/40 bg-[#00E5A0]/10 p-3">
            <span className="opacity-75 block">Validation-Selected Model</span>
            <strong className="text-sm text-[#00E5A0]">{m2.selected_classifier}</strong>
            <div className="font-mono text-[11px] opacity-80">OOF Cutoff: {m2.decision_threshold}</div>
          </div>
          <div className="rounded-xl border border-[#FF4757]/40 bg-[#FF4757]/10 p-3">
            <span className="opacity-75 block">False-Potable Predictions</span>
            <strong className="font-mono text-xl text-[#FF4757]">{falsePotableCount}</strong>
            <div className="text-[11px] opacity-80">True 0 misclassified as Potable (1)</div>
          </div>
          <div className="rounded-xl border border-[#00E5FF]/40 bg-[#00E5FF]/10 p-3">
            <span className="opacity-75 block">Non-Potable Recall (Class 0)</span>
            <strong className="font-mono text-xl text-[#00E5FF]">{(nonPotableRecall * 100).toFixed(1)}%</strong>
            <div className="text-[11px] opacity-80">Precision (0): {(tm2.precision_not_potable_0 * 100).toFixed(1)}%</div>
          </div>
          <div className="rounded-xl border border-slate-500/25 p-3">
            <span className="opacity-75 block">Inspected Bar</span>
            <strong className="text-sm text-[#38BDF8]">{inspectedRow.model}</strong>
            <div className="font-mono text-[11px] opacity-80">
              CV AUC {inspectedRow.cv_roc_auc?.toFixed(4)} • Test AUC {inspectedRow.test_roc_auc?.toFixed(4)}
            </div>
          </div>
        </div>
      </GlassCard>

      {/* Confusion Matrix + Animated ROC Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <GlassCard>
          <h3 className="font-bold text-base mb-1">
            Interactive Confusion Matrix (Test n = 656, cutoff = {m2.decision_threshold})
          </h3>
          <p className="text-xs opacity-70 mb-3">Positive class = Potable (1). Click any cell to inspect screening impact.</p>

          <div className="grid grid-cols-3 gap-2 text-center text-xs max-w-md mx-auto">
            <div />
            <div className="font-bold opacity-75 py-1">Pred 0 (Flagged)</div>
            <div className="font-bold opacity-75 py-1">Pred 1 (Potable)</div>

            <div className="font-bold opacity-75 flex items-center justify-end pr-2">True 0</div>
            <button
              type="button"
              onClick={() => setSelectedCmCell("tn")}
              className={`rounded-xl bg-emerald-500/20 border p-4 cursor-pointer transition ${
                selectedCmCell === "tn" ? "border-[#00E5A0] ring-2 ring-[#00E5A0]/40" : "border-emerald-500/40"
              }`}
            >
              <div className="font-mono text-2xl font-bold text-[#00E5A0]">{cm[0][0]}</div>
              <div className="opacity-75">True Negative</div>
            </button>
            <button
              type="button"
              onClick={() => setSelectedCmCell("fp")}
              className={`rounded-xl bg-red-500/20 border p-4 cursor-pointer transition ${
                selectedCmCell === "fp" ? "border-[#FF4757] ring-2 ring-[#FF4757]/40" : "border-red-500/40"
              }`}
            >
              <div className="font-mono text-2xl font-bold text-[#FF4757]">{cm[0][1]}</div>
              <div className="opacity-75">False-Potable</div>
            </button>

            <div className="font-bold opacity-75 flex items-center justify-end pr-2">True 1</div>
            <button
              type="button"
              onClick={() => setSelectedCmCell("fn")}
              className={`rounded-xl bg-amber-500/20 border p-4 cursor-pointer transition ${
                selectedCmCell === "fn" ? "border-[#FFB020] ring-2 ring-[#FFB020]/40" : "border-amber-500/40"
              }`}
            >
              <div className="font-mono text-2xl font-bold text-[#FFB020]">{cm[1][0]}</div>
              <div className="opacity-75">False Negative</div>
            </button>
            <button
              type="button"
              onClick={() => setSelectedCmCell("tp")}
              className={`rounded-xl bg-cyan-500/20 border p-4 cursor-pointer transition ${
                selectedCmCell === "tp" ? "border-[#00E5FF] ring-2 ring-[#00E5FF]/40" : "border-cyan-500/40"
              }`}
            >
              <div className="font-mono text-2xl font-bold text-[#00E5FF]">{cm[1][1]}</div>
              <div className="opacity-75">True Positive</div>
            </button>
          </div>

          <div className="mt-4 rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-3 text-xs">
            {cmDescriptions[selectedCmCell]}
          </div>

          <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-xl border border-slate-500/20 p-3 font-mono">
              <div className="font-sans font-bold text-[#FFB020] mb-1">Non-Potable Class (0)</div>
              <div>Precision: {tm2.precision_not_potable_0?.toFixed(4)}</div>
              <div>Recall: {tm2.recall_not_potable_0?.toFixed(4)}</div>
              <div>F1-Score: {tm2.f1_not_potable_0?.toFixed(4)}</div>
            </div>
            <div className="rounded-xl border border-slate-500/20 p-3 font-mono">
              <div className="font-sans font-bold text-[#00E5A0] mb-1">Potable Class (1 • Positive)</div>
              <div>Precision: {tm2.precision_potable_1?.toFixed(4)}</div>
              <div>Recall: {tm2.recall_potable_1?.toFixed(4)}</div>
              <div>F1-Score: {tm2.f1_potable_1?.toFixed(4)}</div>
            </div>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="font-bold text-base mb-1">Animated Test ROC Curves (All 8 Classifiers)</h3>
          <p className="text-xs opacity-70 mb-3">True Positive Rate vs False Positive Rate on held-out unseen test split</p>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} name="FPR" />
                <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} name="TPR" />
                <Tooltip />
                <Legend />
                {rocSeries.map((s) => (
                  <Line
                    key={s.name}
                    data={s.points}
                    type="monotone"
                    dataKey="tpr"
                    name={s.name}
                    stroke={s.color}
                    strokeWidth={s.name.startsWith(m2.selected_classifier) ? 3 : 1.7}
                    dot={false}
                    isAnimationActive={!reducedMotion}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Model Comparison Table + Model Limitations */}
      <GlassCard>
        <h3 className="font-bold text-base mb-3">Full Classifier Comparison Table</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 text-left">Classifier</th>
                <th className="py-2 text-left">CV ROC-AUC</th>
                <th className="py-2 text-left">CV Macro-F1</th>
                <th className="py-2 text-left">Test ROC-AUC</th>
                <th className="py-2 text-left">Test Macro-F1 (0.50)</th>
                <th className="py-2 text-left">Precision (1)</th>
                <th className="py-2 text-left">Recall (1)</th>
                <th className="py-2 text-left">Accuracy (0.50)</th>
              </tr>
            </thead>
            <tbody>
              {comp.map((r) => (
                <tr key={r.model} className={`border-b border-slate-500/10 ${r.model === m2.selected_classifier ? "bg-cyan-500/10 font-semibold" : ""}`}>
                  <td className="py-2">{r.model}</td>
                  <td className="py-2 font-mono">{r.cv_roc_auc?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.cv_f1_macro?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_roc_auc?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_f1_macro_at_05?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_precision_potable_at_05?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_recall_potable_at_05?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_accuracy_at_05?.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-4 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3.5 text-xs text-amber-200 flex items-start gap-2.5">
          <AlertTriangle className="w-4 h-4 text-[#FFB020] shrink-0 mt-0.5" />
          <div>
            <strong>Model Limitations:</strong> Class overlap in the 9-parameter space caps ROC-AUC around ~0.68 without biological/microbial features (e.g., E. coli). Therefore, false-potable predictions ({falsePotableCount} on test set) highlight why predictions must trigger confirmatory laboratory testing rather than certifying water safety.
          </div>
        </div>
      </GlassCard>
    </div>
  );
}
