import { motion } from "framer-motion";
import { ArrowRight, FlaskConical, ShieldCheck, Sparkles } from "lucide-react";
import WaterDigitalTwin3D from "../visualizations/WaterDigitalTwin3D.tsx";
import { JalRakshakLogo } from "./UiPrimitives.jsx";

export default function LandingHero({
  onEnterPlatform,
  summary,
  evaluations,
  reducedMotion,
  force2D,
}: {
  onEnterPlatform: (initialPage?: string) => void;
  summary: any;
  evaluations?: any;
  reducedMotion: boolean;
  force2D: boolean;
}) {
  const m2 = evaluations?.member2 || {};
  const clfCount = (m2.classifier_comparison || []).length || 8;
  const regCount = (evaluations?.member1?.comparison || []).length || 7;

  return (
    <div className="relative min-h-screen w-full overflow-hidden flex flex-col justify-between bg-[#030712] text-[#F8FAFC]">
      {/* Volumetric ambient glow + scientific coordinate grid */}
      <div className="pointer-events-none absolute inset-0 scientific-grid opacity-75" />
      <div
        className="pointer-events-none absolute -top-36 left-1/4 w-[580px] h-[580px] rounded-full blur-[140px]"
        style={{ background: "radial-gradient(circle, rgba(0,229,255,0.22), transparent 70%)" }}
      />
      <div
        className="pointer-events-none absolute -bottom-36 right-1/5 w-[520px] h-[520px] rounded-full blur-[140px]"
        style={{ background: "radial-gradient(circle, rgba(139,92,246,0.2), transparent 70%)" }}
      />

      {/* Top minimal glass bar */}
      <header className="relative z-10 max-w-7xl w-full mx-auto px-6 py-5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <JalRakshakLogo className="w-10 h-10" />
          <div>
            <div className="font-display font-bold text-lg tracking-tight text-[#00E5FF]">JALRAKSHAK AI</div>
            <div className="text-[11px] text-slate-400">Environmental Water Intelligence • UN SDG 6</div>
          </div>
        </div>
        <button
          type="button"
          onClick={() => onEnterPlatform("command")}
          className="rounded-full border border-slate-500/40 bg-[#071B2E]/65 backdrop-blur-xl px-4 py-1.5 text-xs font-semibold text-slate-200 hover:text-white hover:border-[#00E5FF]/60 transition cursor-pointer"
        >
          Skip Intro →
        </button>
      </header>

      {/* Main split hero showcase */}
      <main className="relative z-10 max-w-7xl w-full mx-auto px-6 py-6 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        <motion.div
          initial={reducedMotion ? false : { opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55 }}
          className="lg:col-span-6 space-y-6"
        >
          <div className="inline-flex items-center gap-2 rounded-full border border-[#00E5FF]/35 bg-[#00E5FF]/10 px-3.5 py-1.5 text-xs font-semibold text-[#00E5FF]">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Next-Generation 3D Water Intelligence Platform</span>
          </div>

          <div className="space-y-2">
            <div className="font-mono text-xs tracking-[0.26em] uppercase text-[#38BDF8]">
              JALRAKSHAK AI
            </div>
            <h1 className="font-display text-4xl sm:text-5xl lg:text-6xl font-bold tracking-tight leading-[1.06]">
              Intelligence in{" "}
              <span className="bg-gradient-to-r from-[#00E5FF] via-[#38BDF8] to-[#00E5A0] bg-clip-text text-transparent">
                Every Drop.
              </span>
            </h1>
          </div>

          <p className="text-base sm:text-lg text-slate-300 leading-relaxed max-w-xl">
            Spatial 3D water-quality screening combining regression, classification, Isolation Forest anomaly detection,
            PCA clustering, Apriori rule mining, and Explainable AI on real benchmark measurements.
          </p>

          <div className="flex flex-wrap items-center gap-4 pt-2">
            <motion.button
              whileHover={reducedMotion ? undefined : { scale: 1.02, y: -1 }}
              whileTap={reducedMotion ? undefined : { scale: 0.98 }}
              type="button"
              onClick={() => onEnterPlatform("command")}
              className="rounded-2xl bg-gradient-to-r from-[#00E5FF] to-[#00E5A0] px-6 py-3.5 text-sm font-bold text-[#030712] shadow-lg shadow-cyan-500/20 hover:brightness-110 transition flex items-center gap-2 cursor-pointer"
            >
              Enter Intelligence Centre <ArrowRight className="w-4 h-4" />
            </motion.button>
            <motion.button
              whileHover={reducedMotion ? undefined : { scale: 1.02, y: -1 }}
              whileTap={reducedMotion ? undefined : { scale: 0.98 }}
              type="button"
              onClick={() => onEnterPlatform("analyzer")}
              className="rounded-2xl border border-[#38BDF8]/45 bg-[#071B2E]/75 backdrop-blur-xl px-6 py-3.5 text-sm font-bold text-[#F8FAFC] hover:border-[#00E5FF] hover:bg-[#071B2E] transition flex items-center gap-2 cursor-pointer"
            >
              <FlaskConical className="w-4 h-4 text-[#00E5FF]" /> Analyze Water Sample
            </motion.button>
          </div>

          {/* Live dataset metrics */}
          <div className="grid grid-cols-3 gap-3 pt-4 max-w-lg">
            <div className="glass-card rounded-xl p-3">
              <div className="font-mono text-lg font-bold text-[#00E5FF]">
                {summary?.shape?.rows?.toLocaleString() || "3,276"}
              </div>
              <div className="text-[11px] text-slate-400">Water Samples</div>
            </div>
            <div className="glass-card rounded-xl p-3">
              <div className="font-mono text-lg font-bold text-[#00E5A0]">
                {clfCount + regCount + 2} Models
              </div>
              <div className="text-[11px] text-slate-400">Benchmarked ML</div>
            </div>
            <div className="glass-card rounded-xl p-3">
              <div className="font-mono text-lg font-bold text-[#8B5CF6]">9 Axes</div>
              <div className="text-[11px] text-slate-400">Physicochemical</div>
            </div>
          </div>
        </motion.div>

        {/* Right 3D Cinematic Droplet */}
        <motion.div
          initial={reducedMotion ? false : { opacity: 0, scale: 0.94 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.6 }}
          className="lg:col-span-6 relative"
        >
          <div className="glass-card rounded-3xl p-3 sm:p-4 overflow-hidden">
            <WaterDigitalTwin3D
              mode="hero"
              accentHex="#00E5FF"
              reducedMotion={reducedMotion}
              force2D={force2D}
              heightClass="h-[360px] sm:h-[440px]"
              label="H₂O Statistical Twin"
              sublabel="Move cursor for parallax • IOR 1.333 Refraction & GLSL Ripples"
            />
          </div>
        </motion.div>
      </main>

      {/* Bottom mandatory notice */}
      <footer className="relative z-10 max-w-7xl w-full mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-3 text-[11px] text-slate-400 border-t border-slate-800/70">
        <div className="flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-[#FFB020] shrink-0" />
          <span>
            JalRakshak AI is a machine learning-based water-quality screening prototype. Not official drinking-water certification.
          </span>
        </div>
        <div className="font-mono">FastAPI • Scikit-Learn • Three.js</div>
      </footer>
    </div>
  );
}
