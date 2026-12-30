import { motion } from "framer-motion";
import {
  Activity,
  Award,
  Binary,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  Droplets,
  FileSpreadsheet,
  FlaskConical,
  Gauge,
  History,
  Layers,
  Network,
  Radar,
  ShieldCheck,
  SlidersHorizontal,
  TrendingUp,
  Users,
  X,
} from "lucide-react";
import { JalRakshakLogo } from "./UiPrimitives.jsx";

export const NAV_ITEMS = [
  // Section 1: Intelligence
  { id: "command", label: "Command Centre", section: "Intelligence", intelligenceModeVisible: true, icon: Gauge },
  { id: "analyzer", label: "Water Sample Analyzer", section: "Intelligence", intelligenceModeVisible: true, icon: FlaskConical },
  { id: "twin", label: "Water Digital Twin", section: "Intelligence", intelligenceModeVisible: true, icon: Droplets },
  { id: "whatif", label: "What-If Simulation", section: "Intelligence", intelligenceModeVisible: true, icon: SlidersHorizontal },

  // Section 2: Machine Learning Laboratory
  { id: "dataset", label: "Data Intelligence", section: "Machine Learning Laboratory", intelligenceModeVisible: true, icon: Database },
  { id: "concept", label: "Concept Learning", section: "Machine Learning Laboratory", intelligenceModeVisible: false, icon: Binary },
  { id: "regression", label: "Regression Laboratory", section: "Machine Learning Laboratory", intelligenceModeVisible: false, icon: TrendingUp },
  { id: "classification", label: "Classification Arena", section: "Machine Learning Laboratory", intelligenceModeVisible: false, icon: ShieldCheck },
  { id: "anomaly", label: "Anomaly Radar", section: "Machine Learning Laboratory", intelligenceModeVisible: true, icon: Radar },
  { id: "apriori", label: "Association Rule Explorer", section: "Machine Learning Laboratory", intelligenceModeVisible: false, icon: Network },
  { id: "clusters", label: "Water Profile Clustering", section: "Machine Learning Laboratory", intelligenceModeVisible: false, icon: Layers },

  // Section 3: Operations
  { id: "mlops", label: "MLOps Control Centre", section: "Operations", intelligenceModeVisible: false, icon: Cpu },
  { id: "batch", label: "Batch CSV Analysis", section: "Operations", intelligenceModeVisible: true, icon: FileSpreadsheet },
  { id: "history", label: "Reports and History", section: "Operations", intelligenceModeVisible: true, icon: History },
  { id: "syllabus", label: "Syllabus Coverage", section: "Operations", intelligenceModeVisible: false, icon: Award },
  { id: "team", label: "Project and Team", section: "Operations", intelligenceModeVisible: true, icon: Users },
];

export default function Sidebar({
  activePage,
  onSelectPage,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  interfaceMode = "research",
  modelVersion,
}) {
  const sections = ["Intelligence", "Machine Learning Laboratory", "Operations"];
  const visibleItems = NAV_ITEMS.filter((it) => interfaceMode === "research" || it.intelligenceModeVisible);

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between p-3">
      <div>
        <div className="flex items-center justify-between gap-2 pb-4 border-b border-slate-500/20">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <JalRakshakLogo className="w-9 h-9 shrink-0" />
            {!collapsed && (
              <div className="min-w-0">
                <div className="font-display text-base font-bold tracking-tight truncate text-[#00E5FF]">
                  JalRakshak AI
                </div>
                <div className="text-[11px] opacity-70 truncate">Intelligence in Every Drop</div>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label="Toggle sidebar width"
            className="hidden lg:flex p-1.5 rounded-lg hover:bg-sky-500/15 opacity-75 hover:opacity-100 cursor-pointer"
          >
            {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
          </button>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="lg:hidden p-1.5 rounded-lg hover:bg-sky-500/15 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="mt-3 space-y-4" aria-label="Primary Sidebar Navigation">
          {sections.map((sectionName) => {
            const items = visibleItems.filter((i) => i.section === sectionName);
            if (!items.length) return null;
            return (
              <div key={sectionName} className="space-y-1">
                {!collapsed && (
                  <div className="px-3 pb-0.5 text-[10px] font-bold uppercase tracking-wider text-slate-400">
                    {sectionName}
                  </div>
                )}
                {items.map((item) => {
                  const Icon = item.icon;
                  const active = activePage === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        onSelectPage(item.id);
                        onCloseMobile();
                      }}
                      title={collapsed ? item.label : undefined}
                      className={`relative w-full flex items-center gap-3 px-3 py-2 rounded-xl text-xs font-medium transition-all cursor-pointer overflow-hidden ${
                        active
                          ? "text-[#00E5FF] font-semibold"
                          : "hover:bg-sky-500/10 opacity-80 hover:opacity-100 hover:translate-x-0.5"
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="activeNavPill"
                          transition={{ type: "spring", stiffness: 360, damping: 32 }}
                          className="absolute inset-0 rounded-xl bg-[#00E5FF]/15 border border-[#00E5FF]/45 shadow-[0_0_18px_rgba(0,229,255,0.14)]"
                        />
                      )}
                      <Icon className="w-4 h-4 shrink-0 relative z-10" />
                      {!collapsed && <span className="truncate text-left relative z-10">{item.label}</span>}
                    </button>
                  );
                })}
              </div>
            );
          })}
        </nav>
      </div>

      {!collapsed && (
        <div className="pt-3 border-t border-slate-500/20 flex items-center gap-2 px-2 py-1 text-[11px] opacity-70">
          <Activity className="w-3.5 h-3.5 text-[#00E5A0] shrink-0" />
          <span className="truncate font-mono">v{modelVersion || "1.1.0"} • Historical CSV</span>
        </div>
      )}
    </div>
  );

  return (
    <>
      <aside
        className={`no-print hidden lg:block shrink-0 p-3 pr-0 transition-all duration-200 ${
          collapsed ? "w-22" : "w-72"
        }`}
      >
        <div className="sticky top-3 h-[calc(100vh-1.5rem)] rounded-2xl surface-panel border overflow-y-auto shadow-xl">
          {sidebarContent}
        </div>
      </aside>

      {mobileOpen && (
        <div className="no-print fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-black/60 backdrop-blur-sm" onClick={onCloseMobile} />
          <aside className="relative z-10 w-72 surface-panel h-full overflow-y-auto shadow-2xl border-r">
            {sidebarContent}
          </aside>
        </div>
      )}
    </>
  );
}
