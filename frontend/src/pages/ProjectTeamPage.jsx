import { Globe2, Presentation, ShieldAlert } from "lucide-react";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";

export default function ProjectTeamPage({ onOpenPresentation, presetsMeta }) {
  const members = [
    {
      role: "Member 1 — Water-Parameter Prediction",
      files: "src/member1_train.py • mem1.ipynb • mem1_jupyter.py",
      artifact: "models/member1_regressor.joblib",
      scope: "Predicts pH from remaining 8 attributes (excluding pH & Potability); compares OLS LinearRegression, DecisionTreeRegressor, Ridge, RandomForest & HistGradientBoosting using MAE, RMSE, R² + residuals.",
    },
    {
      role: "Member 2 — Classification & Anomaly Detection",
      files: "src/member2_train.py • mem2.ipynb • mem2_jupyter.py",
      artifact: "models/member2_classifier.joblib • models/member2_anomaly.joblib",
      scope: "Benchmarks 7 syllabus classifiers + OOF probability cutoff tuning; runs unsupervised Isolation Forest; analyzes Potable+Anomaly and Non-Potable+Normal disagreements.",
    },
    {
      role: "Member 3 — Water Profile Clustering & Mining",
      files: "src/member3_train.py • mem3.ipynb • mem3_jupyter.py",
      artifact: "models/member3_clusterer.joblib • models/cluster_profiles.json",
      scope: "Applies K-Means, DBSCAN, Agglomerative Hierarchical clustering & Apriori rule mining excluding Potability; evaluates Silhouette & PCA projections with descriptive non-unsafe labels.",
    },
    {
      role: "Member 4 — Integrated FastAPI + React Platform",
      files: "backend/main.py • backend/ml_service.py • backend/database.py • frontend/",
      artifact: "SQLite History • Water Digital Twin • What-If Lab • Printable Reports",
      scope: "Loads saved pipelines without retraining, builds Explainable AI local sensitivity, rule-based lab triage priorities, CSV batch drift monitoring, and 11-page Command Centre UI.",
    },
  ];

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1 max-w-2xl">
            <div className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-400">
              <Globe2 className="w-4 h-4" /> UN Sustainable Development Goal 6: Clean Water and Sanitation
            </div>
            <h2 className="text-2xl font-bold">Project JalRakshak AI — Team &amp; Ethical Charter</h2>
            <p className="text-xs opacity-80 leading-relaxed">
              Built for a six-hour social-impact ML hackathon and aligned with VVCE Semester V Machine Learning (<code>BCIML503</code>).
              Designed to help municipal teams prioritize follow-up laboratory tests faster—never to replace accredited water safety assays.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenPresentation}
            className="rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 px-5 py-3 text-xs font-bold text-[#071521] flex items-center gap-2 hover:brightness-110 cursor-pointer"
          >
            <Presentation className="w-4 h-4" /> Launch 5-Minute Presentation Mode
          </button>
        </div>
      </GlassCard>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {members.map((m) => (
          <GlassCard key={m.role}>
            <h3 className="font-bold text-base text-[#00D9FF]">{m.role}</h3>
            <p className="text-xs opacity-85 mt-2 leading-relaxed">{m.scope}</p>
            <div className="mt-3 pt-3 border-t border-slate-500/20 text-[11px] font-mono space-y-1 opacity-75">
              <div>Code: {m.files}</div>
              <div>Artifact: {m.artifact}</div>
            </div>
          </GlassCard>
        ))}
      </div>

      <GlassCard>
        <div className="flex items-start gap-3">
          <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-2 text-xs leading-relaxed">
            <h3 className="font-bold text-sm">Ethical Implications, Limitations &amp; Data Governance</h3>
            <ul className="list-disc pl-5 space-y-1 opacity-85">
              <li><strong>No Certification Claims:</strong> Screening output does not inspect microbial contamination (e.g., E. coli/coliforms) and never grants official BIS/WHO/EPA potability certification.</li>
              <li><strong>Public Benchmark Scope:</strong> Historical <code>water_potability.csv</code> omits collection geography and lab unit certificates; models should not be misrepresented as local real-time municipal feeds.</li>
              <li><strong>Causality &amp; Correlation:</strong> Explainable AI feature sensitivity reflects model behavior rather than physical causal proof.</li>
              <li><strong>Conservative Triage:</strong> Anomalies, out-of-range measurements, missing sensors, and uncertain classifier scores escalate samples to <em>Further review recommended</em> or <em>High review priority</em>.</li>
            </ul>
          </div>
        </div>
      </GlassCard>
    </div>
  );
}
