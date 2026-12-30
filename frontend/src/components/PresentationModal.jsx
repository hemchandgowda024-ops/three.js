import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Globe2, Maximize2, X } from "lucide-react";
import WaterDigitalTwin3D from "../visualizations/WaterDigitalTwin3D.tsx";

export default function PresentationModal({
  open,
  onClose,
  summary,
  evaluations,
  onNavigatePage,
  reducedMotion = false,
  force2D = false,
}) {
  const [idx, setIdx] = useState(0);

  const m1 = evaluations?.member1 || {};
  const m2 = evaluations?.member2 || {};
  const m3 = evaluations?.member3 || {};
  const tm2 = m2.test_metrics_at_tuned_threshold || {};
  const bestReg = (m1.comparison || []).find((r) => r.model === m1.selected_model) || {};

  const slides = [
    {
      badge: "Slide 1 of 10 • UN SDG 6",
      title: "Social Problem: Clean Water & Rapid Screening",
      subtitle: "Intelligence in Every Drop.",
      accent: "#00E5FF",
      bullets: [
        "Manual water-quality triage delays confirmatory laboratory assays for high-risk samples.",
        "Direct alignment with UN Sustainable Development Goal 6: Clean Water and Sanitation.",
        "JalRakshak AI prioritizes samples for lab testing — never replacing official BIS/WHO/EPA certification.",
      ],
      actionPage: "command",
      actionLabel: "Inspect Command Centre",
    },
    {
      badge: "Slide 2 of 10 • Data Intelligence",
      title: "Dataset Insights & Leakage Prevention",
      subtitle: `${summary?.shape?.rows || 3276} historical records • 9 continuous physicochemical inputs`,
      accent: "#38BDF8",
      bullets: [
        `Class Imbalance: ${summary?.potable_count || 1278} Potable (${summary?.potable_pct || 39}%) vs. ${summary?.non_potable_count || 1998} Non-Potable (${summary?.non_potable_pct || 61}%).`,
        `Missingness: ${summary?.incomplete_rows_count || 1265} rows (${summary?.incomplete_rows_pct || 38.6}%) miss pH, Sulfate, or Trihalomethanes -> train-only median imputation inside Pipelines.`,
        "Raw CSV has 16 block-ordered Potability runs -> canonical shuffled stratified 80/20 split (seed=42).",
      ],
      actionPage: "dataset",
      actionLabel: "Open Data Intelligence",
    },
    {
      badge: "Slide 3 of 10 • Modular MLOps",
      title: "4-Member Integrated 3D Architecture",
      subtitle: "React Three Fiber + FastAPI + Scikit-Learn + SQLite",
      accent: "#8B5CF6",
      bullets: [
        "Member 1 (Regression): Predicts pH from remaining 8 parameters (MAE/RMSE/R²) without Potability leakage.",
        "Member 2 (Classification & Anomaly): 8-classifier benchmark + unsupervised Isolation Forest.",
        "Member 3 (Clustering & Apriori): K-Means, DBSCAN, Hierarchical & Apriori rules excluding Potability.",
        "Member 4 (3D Platform & XAI): FastAPI endpoints, SQLite reports, 3D Digital Twin, DNA Radar & What-If Lab.",
      ],
      actionPage: "mlops",
      actionLabel: "View 3D MLOps Control Centre",
    },
    {
      badge: "Slide 4 of 10 • Member 1",
      title: "3D Regression Laboratory (pH Estimation)",
      subtitle: `Champion: ${m1.selected_model || "RandomForestRegressor"}`,
      accent: "#00E5FF",
      bullets: [
        `Evaluated 7 regressors including SimpleLR, OLS, Ridge, DecisionTree, RandomForest & HistGradientBoosting.`,
        `Unseen Test MAE = ${bestReg.test_mae?.toFixed(4) || "1.2284"}, RMSE = ${bestReg.test_rmse?.toFixed(4) || "1.6027"}, R² = ${bestReg.test_r2?.toFixed(4) || "0.0007"}.`,
        "Honest Scientific Reporting: Weak cross-feature correlation (max |r| <= 0.17) limits pH reconstruction.",
      ],
      actionPage: "regression",
      actionLabel: "Open 3D Regression Lab",
    },
    {
      badge: "Slide 5 of 10 • Member 2",
      title: "Classification Arena & Anomaly Disagreement",
      subtitle: `Champion: ${m2.selected_classifier || "BaggingClassifier"} (Test ROC-AUC ${tm2.roc_auc?.toFixed(4) || "0.6811"})`,
      accent: "#FFB020",
      bullets: [
        "BaggingClassifier leads 5-fold CV ROC-AUC (0.6905) and unseen Test Macro-F1 (0.6152 at OOF cutoff 0.49).",
        `Isolation Forest flags ${m2.anomaly_detection?.test_anomalies_flagged || 28} unseen test outliers without Potability labels.`,
        "Disagreement insight: 13 test rows predicted Potable are flagged as statistical anomalies requiring lab review.",
      ],
      actionPage: "anomaly",
      actionLabel: "Open 3D Anomaly Radar",
    },
    {
      badge: "Slide 6 of 10 • Member 3",
      title: "3D PCA Clustering & Apriori Knowledge Graph",
      subtitle: `${m3.selected_algorithm || "KMeans"} vs. DBSCAN & Hierarchical`,
      accent: "#00E5A0",
      bullets: [
        `KMeans achieved Test Silhouette = ${m3.test_silhouette?.toFixed(4) || "0.0923"} with balanced, interpretable centroids.`,
        "Clusters are described statistically (Elevated vs Lower Sulfate & pH) and never labeled 'safe' or 'unsafe'.",
        "Interactive 3D PCA cluster space + 3D Apriori association graph with Support, Confidence & Lift filters.",
      ],
      actionPage: "clusters",
      actionLabel: "Explore 3D PCA Clusters",
    },
    {
      badge: "Slide 7 of 10 • Signature 3D",
      title: "Interactive 3D Water Digital Twin & DNA Radar",
      subtitle: "9 Orbital Statistical Nodes + Holographic 3D Surface",
      accent: "#00E5FF",
      bullets: [
        "Photorealistic IOR 1.333 refractive droplet shifts color smoothly: Cyan (Neutral), Emerald (Routine), Amber (Review), Red (Anomaly).",
        "Click any of the 9 orbital nodes to inspect measurement, unit, dataset mean, percentile & model contribution.",
        "3D Water DNA Radar compares current sample against Median, Potable, Non-Potable & Cluster Centroid profiles.",
      ],
      actionPage: "twin",
      actionLabel: "Launch 3D Digital Twin",
    },
    {
      badge: "Slide 8 of 10 • Simulation & XAI",
      title: "Dual-Droplet 3D What-If Lab & Explainable AI",
      subtitle: "Hypothetical Perturbation + SHAP Sensitivity",
      accent: "#8B5CF6",
      bullets: [
        "Compare Original vs Modified droplets side by side with live ΔProbability, ΔAnomaly Score & ΔCluster.",
        "Local SHAP PermutationExplainer quantifies how each parameter shifts classifier probability vs global importance.",
        "Explicitly labeled as hypothetical model simulations — not physical water treatment instructions.",
      ],
      actionPage: "whatif",
      actionLabel: "Open 3D What-If Lab",
    },
    {
      badge: "Slide 9 of 10 • Operations",
      title: "Batch Drift Monitor & Printable SQLite Reports",
      subtitle: "Rule-Based Lab Triage + Local Audit Trail",
      accent: "#00E5A0",
      bullets: [
        "Transparent priority rules triage samples into High review priority, Further review recommended, or Routine review.",
        "Batch CSV screening monitors input Z-shift drift and exports downloadable screening CSVs.",
        "Sample analyses persist in local SQLite with one-click printable Water Screening Reports.",
      ],
      actionPage: "history",
      actionLabel: "Open Sample Reports",
    },
    {
      badge: "Slide 10 of 10 • Ethics & Charter",
      title: "Responsible Environmental Intelligence",
      subtitle: "Strict Scientific Honesty & Non-Certification",
      accent: "#FFB020",
      bullets: [
        "Does not detect microbial pathogens (e.g., E. coli) and never grants official drinking-water certification.",
        "Public Kaggle benchmark omits regional units and lab certificates; all metrics are faithfully reported without inflation.",
        "Empowers municipal teams to prioritize scarce laboratory testing resources transparently.",
      ],
      actionPage: "team",
      actionLabel: "Inspect Team & Ethics",
    },
  ];

  useEffect(() => {
    if (!open) return;
    const onKey = (e) => {
      if (e.key === "ArrowRight") setIdx((i) => Math.min(slides.length - 1, i + 1));
      else if (e.key === "ArrowLeft") setIdx((i) => Math.max(0, i - 1));
      else if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, slides.length, onClose]);

  const requestFullscreen = () => {
    if (document.documentElement.requestFullscreen && !document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else if (document.fullscreenElement && document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    }
  };

  if (!open) return null;
  const slide = slides[idx];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#030712]/95 backdrop-blur-xl p-4 sm:p-8">
      <div className="w-full max-w-6xl rounded-3xl border border-cyan-500/35 bg-[#071B2E]/90 p-6 sm:p-10 text-[#F8FAFC] shadow-2xl">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-500/20 pb-4">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-[#00E5FF]">
            <Globe2 className="w-4 h-4" />
            <span>{slide.badge}</span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={requestFullscreen}
              className="rounded-lg border border-slate-500/30 px-3 py-1.5 text-xs font-semibold hover:bg-slate-500/20 flex items-center gap-1 cursor-pointer"
            >
              <Maximize2 className="w-3.5 h-3.5" /> Fullscreen
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Exit Presentation Mode"
              className="rounded-lg border border-slate-500/30 px-3 py-1.5 text-xs font-semibold hover:bg-slate-500/20 flex items-center gap-1 cursor-pointer"
            >
              <X className="w-4 h-4" /> Exit (Esc)
            </button>
          </div>
        </div>

        <div className="py-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center min-h-[340px]">
          <div className="lg:col-span-7 space-y-4">
            <h2 className="font-display text-2xl sm:text-4xl font-bold text-white leading-tight">{slide.title}</h2>
            <p className="text-base sm:text-xl font-medium" style={{ color: slide.accent }}>
              {slide.subtitle}
            </p>
            <ul className="space-y-3 text-sm sm:text-lg text-slate-200 list-disc pl-5 leading-relaxed">
              {slide.bullets.map((b, i) => (
                <li key={i}>{b}</li>
              ))}
            </ul>
          </div>

          <div className="lg:col-span-5">
            <div className="rounded-2xl border border-cyan-500/25 bg-[#030712]/60 p-2">
              <WaterDigitalTwin3D
                mode="mini"
                accentHex={slide.accent}
                reducedMotion={reducedMotion}
                force2D={force2D}
                heightClass="h-64 sm:h-72"
                label={`Slide ${idx + 1}/10`}
                sublabel="Interactive 3D Projector Preview"
              />
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-500/20 pt-5">
          <button
            type="button"
            onClick={() => {
              onClose();
              onNavigatePage(slide.actionPage);
            }}
            className="rounded-xl border border-cyan-400/50 bg-cyan-500/15 px-4 py-2 text-xs sm:text-sm font-bold text-[#00E5FF] hover:bg-cyan-500/25 cursor-pointer"
          >
            Jump to Live 3D View: {slide.actionLabel} →
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={idx === 0}
              onClick={() => setIdx((i) => Math.max(0, i - 1))}
              className="rounded-xl border border-slate-500/30 px-4 py-2 text-xs font-semibold disabled:opacity-35 hover:bg-slate-500/20 flex items-center gap-1 cursor-pointer"
            >
              <ChevronLeft className="w-4 h-4" /> Prev
            </button>
            <span className="text-xs font-mono opacity-75 px-2">
              {idx + 1} / {slides.length}
            </span>
            <button
              type="button"
              disabled={idx === slides.length - 1}
              onClick={() => setIdx((i) => Math.min(slides.length - 1, i + 1))}
              className="rounded-xl bg-[#00E5FF] text-[#030712] px-4 py-2 text-xs font-bold disabled:opacity-35 hover:brightness-110 flex items-center gap-1 cursor-pointer"
            >
              Next <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
