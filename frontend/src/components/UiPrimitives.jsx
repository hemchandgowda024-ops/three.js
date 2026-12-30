import { useEffect, useState } from "react";
import { AlertTriangle, ShieldAlert } from "lucide-react";

export function JalRakshakLogo({ className = "w-9 h-9" }) {
  return (
    <svg viewBox="0 0 64 64" className={className} aria-hidden="true">
      <defs>
        <linearGradient id="jrShieldGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#00E5FF" />
          <stop offset="100%" stopColor="#00E5A0" />
        </linearGradient>
      </defs>
      <path
        d="M32 4L10 13.5v16.2c0 15.2 9.4 27.9 22 31.3 12.6-3.4 22-16.1 22-31.3V13.5L32 4z"
        fill="#071B2E"
        stroke="url(#jrShieldGrad)"
        strokeWidth="3"
      />
      <path
        d="M32 15.5s-10.5 12.2-10.5 20.3a10.5 10.5 0 0 0 21 0c0-8.1-10.5-20.3-10.5-20.3z"
        fill="url(#jrShieldGrad)"
        opacity="0.92"
      />
      <path
        d="M27.5 36.5a4.8 4.8 0 0 0 4.5 3.5"
        fill="none"
        stroke="#030712"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function AnimatedCounter({ value, decimals = 0, suffix = "" }) {
  const target = Number(value) || 0;
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    let rafId;
    const duration = 650;
    const startTime = performance.now();

    const tick = (now) => {
      const progress = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(target * eased);
      if (progress < 1) rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [target]);

  return (
    <span>
      {decimals > 0 ? display.toFixed(decimals) : Math.round(display).toLocaleString()}
      {suffix}
    </span>
  );
}

export function GlassCard({ children, className = "" }) {
  return <div className={`glass-card rounded-2xl p-5 shadow-sm ${className}`}>{children}</div>;
}

export function MandatoryDisclaimer({ text }) {
  return (
    <div
      role="alert"
      className="flex items-start gap-3 rounded-xl border border-amber-500/45 bg-amber-500/12 px-4 py-3 text-xs sm:text-sm"
    >
      <ShieldAlert className="w-5 h-5 shrink-0 text-[#FFB020] mt-0.5" />
      <p className="m-0 leading-relaxed font-medium opacity-95">{text}</p>
    </div>
  );
}

export function ComponentUnavailable({ title, message }) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200">
      <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0" />
      <div>
        <strong className="block">{title} Unavailable</strong>
        <span className="opacity-85">{message || "Model artifact missing or failed to load."}</span>
      </div>
    </div>
  );
}

export function PriorityBadge({ level }) {
  const styles = {
    "High review priority": "bg-red-500/15 text-red-400 border-red-500/40",
    "Further review recommended": "bg-amber-500/15 text-amber-400 border-amber-500/40",
    "Routine review": "bg-emerald-500/15 text-emerald-400 border-emerald-500/40",
  };
  return (
    <span className={`inline-flex items-center rounded-full border px-3 py-1 text-xs font-semibold ${styles[level] || "bg-sky-500/15 text-sky-400 border-sky-500/40"}`}>
      {level}
    </span>
  );
}

export function CorrelationHeatmap({ matrix }) {
  if (!matrix?.columns?.length) return null;
  const cols = matrix.columns;
  const vals = matrix.values;

  const cellColor = (v) => {
    const abs = Math.min(1, Math.abs(v));
    if (v >= 0) return `rgba(0, 217, 255, ${0.1 + abs * 0.65})`;
    return `rgba(239, 68, 68, ${0.1 + abs * 0.65})`;
  };

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[11px] border-collapse">
        <thead>
          <tr>
            <th className="p-1.5 text-left opacity-70">Feature</th>
            {cols.map((c) => (
              <th key={c} className="p-1.5 text-center font-semibold opacity-80 whitespace-nowrap">
                {c.slice(0, 7)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cols.map((rowName, r) => (
            <tr key={rowName}>
              <td className="p-1.5 font-semibold whitespace-nowrap">{rowName}</td>
              {cols.map((colName, c) => {
                const v = vals[r][c];
                return (
                  <td
                    key={colName}
                    className="p-1.5 text-center font-mono rounded-sm border border-slate-700/20"
                    style={{ backgroundColor: cellColor(v) }}
                    title={`${rowName} vs ${colName}: ${v}`}
                  >
                    {v.toFixed(2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Interactive3DPca({ points, explained }) {
  const [yaw, setYaw] = useState(0.65);
  const [pitch, setPitch] = useState(0.45);
  const [hovered, setHovered] = useState(null);

  if (!points?.length) return null;

  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);

  const projected = points
    .map((pt) => {
      const x1 = pt.pc1 * cosY - pt.pc3 * sinY;
      const z1 = pt.pc1 * sinY + pt.pc3 * cosY;
      const y2 = pt.pc2 * cosP - z1 * sinP;
      const z2 = pt.pc2 * sinP + z1 * cosP;
      const scale = 3.6 / (4.8 + z2 * 0.35);
      return {
        ...pt,
        sx: 230 + x1 * 48 * scale,
        sy: 155 - y2 * 48 * scale,
        depth: z2,
        r: Math.max(2.4, Math.min(6, 3.6 * scale)),
      };
    })
    .sort((a, b) => a.depth - b.depth);

  const colors = ["#00D9FF", "#10B981", "#F59E0B", "#EC4899"];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
        <span className="opacity-80">
          3D PCA Projection (PC1 {((explained?.[0] || 0) * 100).toFixed(1)}%, PC2 {((explained?.[1] || 0) * 100).toFixed(1)}%, PC3 {((explained?.[2] || 0) * 100).toFixed(1)}%)
        </span>
        <div className="flex items-center gap-4">
          <label className="flex items-center gap-2">
            Yaw <input type="range" min="-3.14" max="3.14" step="0.05" value={yaw} onChange={(e) => setYaw(Number(e.target.value))} />
          </label>
          <label className="flex items-center gap-2">
            Pitch <input type="range" min="-1.4" max="1.4" step="0.05" value={pitch} onChange={(e) => setPitch(Number(e.target.value))} />
          </label>
        </div>
      </div>

      <svg viewBox="0 0 460 310" className="w-full rounded-xl border border-slate-700/30 bg-[#071521]/90">
        {projected.map((pt) => (
          <circle
            key={pt.sample_id}
            cx={pt.sx}
            cy={pt.sy}
            r={hovered?.sample_id === pt.sample_id ? 7 : pt.r}
            fill={colors[pt.cluster % colors.length]}
            fillOpacity={0.78}
            stroke={hovered?.sample_id === pt.sample_id ? "#fff" : "none"}
            strokeWidth={1.5}
            style={{ cursor: "pointer" }}
            onMouseEnter={() => setHovered(pt)}
          />
        ))}
        {hovered && (
          <text x="12" y="294" fill="#F1F5F9" fontSize="11" fontFamily="monospace">
            Sample #{hovered.sample_id} | Cluster {hovered.cluster} | True Potability: {hovered.potable} | PC=({hovered.pc1}, {hovered.pc2}, {hovered.pc3})
          </text>
        )}
      </svg>
    </div>
  );
}
